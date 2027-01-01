import asyncio
import base64
import importlib
import json
import logging
import os
import re
import sys
import time
import traceback
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from itertools import chain
from typing import Final, List, TypeAlias, cast
from unittest.mock import MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.prompt_templates.common_utils import (
    get_completion_messages,
)
from litellm.litellm_core_utils.prompt_templates.factory import (
    DEFAULT_USER_CONTINUE_MESSAGE,
    EMPTY_TEXT_PLACEHOLDER,
    BEDROCK_DOCUMENT_PLACEHOLDER_TEXT,
    THOUGHT_SIGNATURE_SEPARATOR,
    BedrockConverseMessagesProcessor,
    BedrockImageProcessor,
    _bedrock_converse_messages_pt,
    _bedrock_tools_pt,
    _convert_to_bedrock_tool_call_invoke,
    _convert_to_bedrock_tool_call_result,
    _rename_duplicate_bedrock_document_names,
    anthropic_messages_pt,
    anthropic_pt,
    claude_2_1_pt,
    convert_generic_image_chunk_to_openai_image_obj,
    convert_to_anthropic_image_obj,
    convert_to_anthropic_tool_invoke,
    convert_to_anthropic_tool_result,
    convert_to_gemini_tool_call_result,
    convert_to_ollama_image,
    convert_url_to_base64,
    create_anthropic_image_param,
    custom_prompt,
    encode_tool_call_id_with_signature,
    function_call_prompt,
    get_thought_signature_from_tool,
    get_tool_calls_from_response,
    has_tool_with_name,
    llama_2_chat_pt,
    make_valid_bedrock_tool_name,
    map_system_message_pt,
    ollama_pt,
    parse_mime_type,
    prompt_factory,
    response_schema_prompt,
    sanitize_anthropic_tool_use_id,
    sanitize_messages_for_tool_calling,
)
from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS
from litellm.litellm_core_utils.prompt_templates.reasoning_utils import (
    encrypted_reasoning_signature,
)
from litellm.llms.anthropic.completion.transformation import AnthropicTextConfig
from litellm.llms.bedrock.chat.invoke_transformations.base_invoke_transformation import AmazonInvokeConfig
from litellm.llms.codestral.completion.handler import CodestralTextCompletion
from litellm.llms.ollama.completion.transformation import OllamaConfig
from litellm.llms.petals.completion import handler as petals_handler
from litellm.llms.predibase.chat.transformation import PredibaseConfig
from litellm.llms.sagemaker.completion.transformation import SagemakerConfig
from litellm.llms.vertex_ai.gemini.transformation import gemini_convert_messages_with_history
from litellm.llms.vllm.completion import handler as vllm_handler
from tests.thinking_after_text import FIRST, MESSAGES, SECOND, TURN
from litellm.llms.watsonx.common_utils import _convert_watsonx_messages_core
from litellm.types.llms.bedrock import BedrockConverseReasoningContentBlock
from litellm.types.llms.bedrock import ContentBlock as BedrockContentBlock
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionToolMessage,
    ChatCompletionUserMessage,
)
from litellm.types.utils import ChatCompletionMessageToolCall, Function, ModelResponse, TextCompletionResponse
from litellm.utils import (
    Rules,
    function_setup,
    messages_without_foreign_thought_signatures,
    validate_and_fix_openai_messages,
)
from litellm.litellm_core_utils.model_cost_table import publish
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome

READ_FILE: Final[list[object]] = [{"name": "read_file", "description": "Read the contents of a file."}]
USER_TURN: Final[dict[str, object]] = {"role": "user", "content": "Read the file."}
HELPFUL_PART: Final[dict[str, object]] = {"type": "text", "text": "You are helpful."}


def _ollama_function_call_prompt(
    messages: list[dict[str, object]], functions: list[object], drop_params: bool = False
) -> list[dict[str, object]]:
    return function_call_prompt(messages, functions, model="llama3", llm_provider="ollama", drop_params=drop_params)


def _read_file_prompt() -> object:
    prompt: Final = _ollama_function_call_prompt([USER_TURN], READ_FILE)[-1]["content"]
    assert "Read the contents of a file." in str(prompt)
    return prompt


@pytest.mark.parametrize(
    ("history", "expected"),
    (
        ((USER_TURN,), lambda prompt: [USER_TURN, {"role": "system", "content": prompt}]),
        (
            ({"role": "system", "content": "You are helpful."}, USER_TURN),
            lambda prompt: [{"role": "system", "content": f"You are helpful. {prompt}"}, USER_TURN],
        ),
        (
            ({"role": "system", "content": [HELPFUL_PART]}, USER_TURN),
            lambda prompt: [
                {"role": "system", "content": [HELPFUL_PART, {"type": "text", "text": f" {prompt}"}]},
                USER_TURN,
            ],
        ),
        (
            ({"role": "system", "content": "You are helpful."}, USER_TURN, {"role": "system", "content": "Be brief."}),
            lambda prompt: [
                {"role": "system", "content": f"You are helpful. {prompt}"},
                USER_TURN,
                {"role": "system", "content": f"Be brief. {prompt}"},
            ],
        ),
    ),
    ids=("no_system", "string_content", "list_content", "two_system_messages"),
)
def test_function_call_prompt_sends_the_schema_once_per_turn_of_a_reused_history(
    history: tuple[dict[str, object], ...],
    expected: Callable[[object], list[dict[str, object]]],
) -> None:
    reused_history: Final = deepcopy(list(history))

    turns: Final = tuple(_ollama_function_call_prompt(reused_history, READ_FILE) for _ in range(3))

    assert reused_history == list(history)
    assert all(turn == expected(_read_file_prompt()) for turn in turns)


UNREADABLE_SYSTEM_CONTENT: Final = pytest.mark.parametrize(
    "content",
    (
        None,
        {"type": "text", "text": "private system prompt"},
        ({"type": "text", "text": "private system prompt"},),
        {"private system prompt"},
        (part for part in ("private system prompt",)),
    ),
    ids=("none", "dict", "tuple", "set", "generator"),
)


@UNREADABLE_SYSTEM_CONTENT
def test_function_call_prompt_answers_400_for_unreadable_system_content_without_echoing_it(content: object) -> None:
    with pytest.raises(litellm.BadRequestError) as error:
        _ollama_function_call_prompt([{"role": "system", "content": content}, USER_TURN], READ_FILE)

    assert error.value.status_code == 400
    assert "private system prompt" not in str(error.value)


@UNREADABLE_SYSTEM_CONTENT
def test_function_call_prompt_sends_only_the_function_prompt_for_unreadable_content_under_drop_params(
    content: object,
) -> None:
    prompted: Final = _ollama_function_call_prompt(
        [{"role": "system", "content": content}, USER_TURN], READ_FILE, drop_params=True
    )

    assert prompted == [{"role": "system", "content": _read_file_prompt()}, USER_TURN]


def test_function_call_prompt_lets_the_model_answer_after_a_function_result() -> None:
    messages: Final[list[dict[str, object]]] = [{"role": "system", "content": "Be terse."}]

    prompted: Final = _ollama_function_call_prompt(messages, [{"name": "get_weather"}])

    system: Final = str(prompted[0]["content"])
    assert "JSON OUTPUT ONLY" not in system
    assert "reply to the user in plain text instead of calling a function again" in system
    assert "{'name': 'get_weather'}" in system


@pytest.mark.parametrize(
    ("thought_signature", "expected"),
    [
        ("encoded-signature", "call_123__thought__encoded-signature"),
        (None, "call_123"),
        ("", "call_123"),
    ],
)
def test_encode_tool_call_id_with_signature(thought_signature, expected):
    assert encode_tool_call_id_with_signature("call_123", thought_signature) == expected


@pytest.mark.parametrize(
    ("tool", "expected"),
    [
        ({"provider_specific_fields": {"thought_signature": "tool-signature"}}, "tool-signature"),
        (
            {"function": {"provider_specific_fields": {"thought_signature": "function-signature"}}},
            "function-signature",
        ),
        (
            {"id": encode_tool_call_id_with_signature("call_123", "ZW1iZWRkZWQtc2lnbmF0dXJl")},
            "ZW1iZWRkZWQtc2lnbmF0dXJl",
        ),
        ({}, None),
    ],
)
def test_get_thought_signature_from_tool(tool, expected):
    assert get_thought_signature_from_tool(tool) == expected


@pytest.mark.parametrize(
    ("base64_data", "expected"),
    [
        ("data:image/png;base64,encoded-image", "image/png"),
        ("data:application/pdf;base64,encoded-document", "application/pdf"),
        ("not-a-data-url", None),
    ],
)
def test_parse_mime_type(base64_data, expected):
    assert parse_mime_type(base64_data) == expected


@pytest.mark.parametrize(
    ("message", "expected_error"),
    [
        ({"type": "file"}, "missing the required 'file' field"),
        ({"type": "file", "file": {}}, "file_data and file_id cannot both be None"),
    ],
)
def test_process_file_message_rejects_missing_file_data(message, expected_error):
    with pytest.raises(litellm.BadRequestError, match=expected_error):
        BedrockConverseMessagesProcessor.process_file_message(message)


def _get_gemini_function_response_inline_data_parts(result):
    assert isinstance(result, list), "expected Gemini parts list"
    assert len(result) == 1, "multimodal function responses should stay in one part"
    function_response_part = result[0]
    assert "inline_data" not in function_response_part, "inline_data should be nested under function_response.parts"
    function_response = function_response_part["function_response"]
    nested_parts = function_response["parts"]
    return [part["inline_data"] for part in nested_parts if "inline_data" in part]


def test_ollama_pt_simple_messages():
    """Test basic functionality with simple text messages"""
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "assistant", "content": "How can I help you?"},
        {"role": "user", "content": "Hello"},
    ]

    result = ollama_pt(model="llama2", messages=messages)

    expected_prompt = (
        "### System:\nYou are a helpful assistant\n\n### Assistant:\nHow can I help you?\n\n### User:\nHello\n\n"
    )
    assert isinstance(result, dict)
    assert result["prompt"] == expected_prompt
    assert result["images"] == []


@pytest.mark.parametrize(
    ("assistant_content", "rendered_prefix"),
    [("", ""), ("Checking calc.py", "Checking calc.py\n")],
)
def test_ollama_pt_renders_tool_calls_in_function_prompt_format(assistant_content: str, rendered_prefix: str):
    messages: Final = [
        {"role": "user", "content": "Fix calc.py"},
        {
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"filePath": "calc.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "def add(a, b): return a - b"},
    ]

    result: Final = ollama_pt(model="gemma4:31b", messages=messages)

    assert result["prompt"] == (
        "### User:\nFix calc.py\n\n"
        f'### Assistant:\n{rendered_prefix}{{"name": "read", "arguments": {{"filePath": "calc.py"}}}}\n\n'
        "### User:\ndef add(a, b): return a - b\n\n"
    )


def test_ollama_pt_consecutive_user_messages():
    """Test handling consecutive user messages"""
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "How can I help you?"},
        {"role": "user", "content": "How are you?"},
        {"role": "assistant", "content": "I'm good, thanks!"},
        {"role": "user", "content": "I am well too."},
    ]

    result = ollama_pt(model="llama2", messages=messages)

    # Consecutive user messages should be merged
    expected_prompt = "### User:\nHello\n\n### Assistant:\nHow can I help you?\n\n### User:\nHow are you?\n\n### Assistant:\nI'm good, thanks!\n\n### User:\nI am well too.\n\n"
    assert isinstance(result, dict)
    assert result["prompt"] == expected_prompt


def _ollama_tool_turn(*results: object) -> list[dict]:
    call: Final = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
    }
    return [
        {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        *({"role": "tool", "tool_call_id": "call_1", "content": result} for result in results),
    ]


@pytest.mark.parametrize(
    ("results", "forwarded"),
    [
        pytest.param(("Paris: 22 degrees", "Sky: clear"), "Paris: 22 degrees\nSky: clear", id="two-tool-messages"),
        pytest.param(
            ([{"type": "text", "text": "Paris: 22 degrees"}, {"type": "text", "text": "clear skies"}],),
            "Paris: 22 degrees\nclear skies",
            id="text-parts-of-one-tool-message",
        ),
        pytest.param(
            ([{"type": "text", "text": "Paris: 22 degrees"}], "Sky: clear"),
            "Paris: 22 degrees\nSky: clear",
            id="text-part-then-string",
        ),
        pytest.param(
            ([{"type": "text", "text": ""}, {"type": "text", "text": "clear skies"}],),
            "clear skies",
            id="empty-text-part-adds-no-blank-line",
        ),
    ],
)
def test_ollama_pt_separates_merged_tool_results_with_a_newline(results: tuple[object, ...], forwarded: str):
    result: Final = ollama_pt(model="llama2", messages=_ollama_tool_turn(*results))

    assert isinstance(result, dict)
    assert result["prompt"].endswith(f"### User:\n{forwarded}\n\n"), result["prompt"]


@pytest.mark.parametrize("content", [22, 22.5, True, {"temperature": 22}], ids=type)
def test_ollama_pt_rejects_non_text_tool_content_as_a_bad_request(content: object):
    with pytest.raises(litellm.BadRequestError) as excinfo:
        ollama_pt(model="llama2", messages=_ollama_tool_turn(content))

    assert excinfo.value.status_code == 400
    assert "content" in excinfo.value.message
    assert "tool message at index 2" in excinfo.value.message
    assert type(content).__name__ in excinfo.value.message


@pytest.mark.parametrize(
    ("part", "expected_detail"),
    (
        ({"type": "image_url", "image_url": None}, "NoneType image_url"),
        ({"type": "text", "text": 22}, "int text part"),
        ({"type": "text"}, "text part with no text"),
        ({"type": "image_url"}, "image_url part with no image_url"),
        ({"type": "image_url", "image_url": {"detail": "high"}}, "image_url object without a url string"),
        ("hello", "str content part"),
    ),
    ids=(
        "none-image-url",
        "int-text",
        "text-without-text",
        "image-url-without-image-url",
        "image-url-object-without-url",
        "str-part",
    ),
)
def test_ollama_pt_rejects_a_malformed_content_part_as_a_bad_request(part: object, expected_detail: str):
    messages: Final = [{"role": "user", "content": [part]}]

    with pytest.raises(litellm.BadRequestError) as excinfo:
        ollama_pt(model="llava", messages=messages)

    assert excinfo.value.status_code == 400
    assert "user message at index 0" in excinfo.value.message
    assert expected_detail in excinfo.value.message


def test_convert_to_ollama_image_downloads_an_http_image_url_to_bare_base64(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    png_bytes: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="
    )
    image_url: Final = f"https://images.example.com/{uuid.uuid4()}.png"

    with respx.mock:
        route: Final = respx.get(image_url).mock(
            return_value=httpx.Response(200, content=png_bytes, headers={"content-type": "image/png"})
        )
        result: Final = convert_to_ollama_image(image_url)

    assert route.call_count == 1
    assert result == base64.b64encode(png_bytes).decode("utf-8")


@pytest.mark.asyncio
def test_anthropic_messages_pt_drops_the_stream_index_from_replayed_thinking_blocks():
    """Streamed thinking blocks carry the OpenAI SDK list-position `index`. Anthropic's native thinking block schema
    rejects unknown fields, so the field must not reach the request when a client replays the streamed message"""
    messages: Final = [
        {"role": "user", "content": "Capital of France?"},
        {
            "role": "assistant",
            "content": "Paris",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "Step 1.", "signature": "sig-a", "index": 0},
                {"type": "redacted_thinking", "data": "EmwKAhgB", "index": 1},
            ],
        },
        {"role": "user", "content": "And Spain?"},
    ]

    replayed: Final = anthropic_messages_pt(messages=messages, model="claude-haiku-4-5", llm_provider="anthropic")

    assert replayed[1]["content"] == [
        {"type": "thinking", "thinking": "Step 1.", "signature": "sig-a"},
        {"type": "redacted_thinking", "data": "EmwKAhgB"},
        {"type": "text", "text": "Paris"},
    ]


@pytest.mark.parametrize(
    ("model", "expected_content"),
    (
        (
            "global.anthropic.claude-haiku-5-5",
            [
                {"reasoningContent": {"reasoningText": {"text": "pondering", "signature": "signed-reasoning"}}},
                {"text": "hello"},
            ],
        ),
        ("global.zai.glm-5.3", [{"text": "hello"}]),
        ("amazon.nova-pro-v1:0", [{"text": "hello"}]),
        ("converse/us.openai.gpt-6-luna", [{"text": "hello"}]),
    ),
)
def test_bedrock_converse_replays_signed_thinking_only_to_claude(
    model: str, expected_content: Sequence[Mapping[str, object]]
) -> None:
    body: Final = litellm.AmazonConverseConfig().transform_request(
        model=model,
        messages=[
            ChatCompletionUserMessage(role="user", content="hi"),
            ChatCompletionAssistantMessage(
                role="assistant",
                content="hello",
                thinking_blocks=[{"type": "thinking", "thinking": "pondering", "signature": "signed-reasoning"}],
            ),
            ChatCompletionUserMessage(role="user", content="continue"),
        ],
        optional_params={},
        litellm_params={},
        headers={},
    )
    assert body["messages"] == [
        {"role": "user", "content": [{"text": "hi"}]},
        {"role": "assistant", "content": expected_content},
        {"role": "user", "content": [{"text": "continue"}]},
    ]


async def test_anthropic_bedrock_thinking_blocks_with_none_content():
    """
    Test the specific function that processes thinking_blocks when content is None
    """
    mock_assistant_message = {
        "content": "None",  # content is None
        "role": "assistant",
        "thinking_blocks": [
            {
                "type": "thinking",
                "thinking": "This is a test thinking block",
                "signature": "test-signature",
            }
        ],
        "reasoning_content": "This is the reasoning content",
    }
    messages = [
        {"role": "user", "content": "What is the capital of France?"},
        mock_assistant_message,
    ]

    # test _bedrock_converse_messages_pt_async
    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
        llm_provider="bedrock",
    )

    # verify the result
    assert len(result) == 2
    assert result[1]["content"][0]["reasoningContent"]["reasoningText"]["text"] == "This is a test thinking block"


def test_bedrock_converse_assistant_with_empty_thinking_block_and_tool_calls():
    """
    Regression: Claude Code (with extended thinking enabled) replays prior
    assistant turns that include an empty thinking block alongside tool_use
    blocks, e.g.

        content=[
            {"type": "text", "text": ""},
            {"type": "thinking", "thinking": "", "signature": ""},
            {"type": "tool_use", ...},
        ]

    After the Anthropic→OpenAI adapter, this becomes assistant message with
    content="" and thinking_blocks=[{thinking:"", signature:""}] plus
    tool_calls. The Bedrock Converse fallback for unsigned reasoning content
    was emitting `BedrockContentBlock(text="")`, which Bedrock rejects with:

        "The text field in the ContentBlock object at messages.X.content.0
         is blank."

    Verify no blank-text ContentBlocks are produced.
    """
    messages = [
        {"role": "user", "content": "tell me about this repo"},
        {
            "role": "assistant",
            "content": "",
            "thinking_blocks": [
                {"type": "thinking", "thinking": "", "signature": ""},
            ],
            "tool_calls": [
                {
                    "id": "tooluse_aC8Izm8kl5DqVkgLA4XqcH",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command": "ls"}'},
                },
                {
                    "id": "tooluse_31BEsgAjDwZxsUofwmdVPS",
                    "type": "function",
                    "function": {"name": "Bash", "arguments": '{"command": "pwd"}'},
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_aC8Izm8kl5DqVkgLA4XqcH",
            "content": "file1\nfile2",
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_31BEsgAjDwZxsUofwmdVPS",
            "content": "/repo",
        },
    ]

    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="us.anthropic.claude-opus-4-7",
        llm_provider="bedrock",
    )

    assistant_blocks = [m for m in result if m["role"] == "assistant"]
    assert len(assistant_blocks) == 1
    for block in assistant_blocks[0]["content"]:
        if "text" in block:
            assert block["text"].strip(), f"Bedrock Converse rejects blank-text ContentBlocks; got {block!r}"
    # toolUse blocks must still be present
    tool_use_blocks = [b for b in assistant_blocks[0]["content"] if "toolUse" in b]
    assert len(tool_use_blocks) == 2


_NATIVE_REDACTED_DATA: Final = "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP"
_CONVERSE_REDACTED_DATA: Final = base64.b64encode(_NATIVE_REDACTED_DATA.encode()).decode()
REASONING_PLACEMENTS: Final = pytest.mark.parametrize(
    "placement", ["thinking_blocks", "content", "both", "first-block-in-content", "last-block-in-content"]
)


def _assistant_with_reasoning(
    placement: str, reasoning: Sequence[Mapping[str, object]], text: str
) -> Mapping[str, object]:
    in_content: Final = {"role": "assistant", "content": [*reasoning, {"type": "text", "text": text}]}
    return {
        "thinking_blocks": {"role": "assistant", "content": text, "thinking_blocks": list(reasoning)},
        "content": in_content,
        "both": {**in_content, "thinking_blocks": list(reasoning)},
        "first-block-in-content": {
            "role": "assistant",
            "content": [*reasoning[:1], {"type": "text", "text": text}],
            "thinking_blocks": list(reasoning),
        },
        "last-block-in-content": {
            "role": "assistant",
            "content": [*reasoning[-1:], {"type": "text", "text": text}],
            "thinking_blocks": list(reasoning),
        },
    }[placement]


SPLIT_REASONING: Final = pytest.mark.parametrize(
    ("in_content", "in_thinking_blocks"),
    [((0, 2), (0, 1, 2)), ((0, 1, 2), (1,))],
    ids=["middle-block-only-in-thinking-blocks", "outer-blocks-only-in-content"],
)


COPY_TEXT: Final = pytest.mark.parametrize("copy_text", ["", "First"], ids=["emptied", "trimmed"])


def _assistant_with_split_reasoning(
    reasoning: Sequence[Mapping[str, object]], in_content: Sequence[int], in_thinking_blocks: Sequence[int], text: str
) -> Mapping[str, object]:
    return {
        "role": "assistant",
        "content": [*(reasoning[index] for index in in_content), {"type": "text", "text": text}],
        "thinking_blocks": [reasoning[index] for index in in_thinking_blocks],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@REASONING_PLACEMENTS
async def test_bedrock_converse_replays_redacted_thinking_as_redacted_content(use_async: bool, placement: str):
    """A redacted_thinking block that Bedrock returned must go back as reasoningContent.redactedContent,
    in order, ahead of text and toolUse. It used to collapse into an empty unsigned reasoningText and get dropped.
    Sent twice, when the history carries it in content and thinking_blocks, Bedrock 400s that it was modified."""
    bedrock_reasoning_blocks: Final[list[BedrockConverseReasoningContentBlock]] = [
        {"reasoningText": {"text": "Let me look this up.", "signature": "sig-abc"}},
        {"redactedContent": _CONVERSE_REDACTED_DATA},
    ]
    thinking_blocks: Final = litellm.AmazonConverseConfig()._transform_thinking_blocks(bedrock_reasoning_blocks)
    assistant_text: Final = "Checking the weather."
    assistant_message: Final = _assistant_with_reasoning(placement, thinking_blocks, assistant_text)
    messages: Final = [
        {"role": "user", "content": "What's the weather in Paris?"},
        {
            **assistant_message,
            "tool_calls": [
                {
                    "id": "tooluse_weather_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tooluse_weather_1", "content": "18C, sunny"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assistant_content: Final = next(m["content"] for m in result if m["role"] == "assistant")
    assert assistant_content == [
        {"reasoningContent": bedrock_reasoning_blocks[0]},
        {"reasoningContent": bedrock_reasoning_blocks[1]},
        {"text": assistant_text},
        {"toolUse": {"toolUseId": "tooluse_weather_1", "name": "get_weather", "input": {"city": "Paris"}}},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@COPY_TEXT
async def test_bedrock_converse_sends_a_signed_block_once_when_thinking_blocks_holds_other_text(
    use_async: bool, copy_text: str
):
    bedrock_reasoning_blocks: Final[list[BedrockConverseReasoningContentBlock]] = [
        {"reasoningText": {"text": "First.", "signature": "sig-1"}},
        {"redactedContent": _CONVERSE_REDACTED_DATA},
    ]
    reasoning: Final = litellm.AmazonConverseConfig()._transform_thinking_blocks(bedrock_reasoning_blocks)
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [*reasoning, {"type": "text", "text": "hello"}],
            "thinking_blocks": [{**reasoning[0], "thinking": copy_text}, reasoning[1]],
        },
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert result[1] == {
        "role": "assistant",
        "content": [*({"reasoningContent": block} for block in bedrock_reasoning_blocks), {"text": "hello"}],
    }


_WEATHER_TOOL_CALL: Final = {
    "id": "tooluse_weather_1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}


def _block_split_across_assistant_messages(blocks: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "What's the weather in Paris?"},
        {"role": "assistant", "content": list(blocks)},
        {"role": "assistant", "content": None, "thinking_blocks": list(blocks), "tool_calls": [_WEATHER_TOOL_CALL]},
        {"role": "tool", "tool_call_id": "tooluse_weather_1", "content": "18C, sunny"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_sends_a_block_once_when_two_assistant_messages_carry_it(use_async: bool):
    bedrock_reasoning_blocks: Final[list[BedrockConverseReasoningContentBlock]] = [
        {"reasoningText": {"text": "Let me look this up.", "signature": "sig-abc"}},
        {"redactedContent": _CONVERSE_REDACTED_DATA},
    ]
    reasoning: Final = litellm.AmazonConverseConfig()._transform_thinking_blocks(bedrock_reasoning_blocks)
    messages: Final = _block_split_across_assistant_messages(reasoning)
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert result[1] == {
        "role": "assistant",
        "content": [
            *({"reasoningContent": block} for block in bedrock_reasoning_blocks),
            {"toolUse": {"toolUseId": "tooluse_weather_1", "name": "get_weather", "input": {"city": "Paris"}}},
        ],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@SPLIT_REASONING
async def test_bedrock_converse_keeps_reasoning_order_across_content_and_thinking_blocks(
    use_async: bool, in_content: Sequence[int], in_thinking_blocks: Sequence[int]
):
    """A reasoning block only one of content and thinking_blocks carries goes back in its original place."""
    bedrock_reasoning_blocks: Final[list[BedrockConverseReasoningContentBlock]] = [
        {"reasoningText": {"text": "First.", "signature": "sig-1"}},
        {"redactedContent": _CONVERSE_REDACTED_DATA},
        {"reasoningText": {"text": "Third.", "signature": "sig-3"}},
    ]
    reasoning: Final = litellm.AmazonConverseConfig()._transform_thinking_blocks(bedrock_reasoning_blocks)
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_split_reasoning(reasoning, in_content, in_thinking_blocks, "hello"),
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert result[1] == {
        "role": "assistant",
        "content": [*({"reasoningContent": block} for block in bedrock_reasoning_blocks), {"text": "hello"}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("entry", [None, "not a block"], ids=["none", "string"])
async def test_bedrock_converse_skips_a_thinking_blocks_entry_that_is_not_a_block(use_async: bool, entry: object):
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "thinking_blocks": [entry]},
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert result[1] == {"role": "assistant", "content": [{"text": "hello"}]}


MALFORMED_THINKING: Final = pytest.mark.parametrize(
    "malformed",
    [
        {"type": "thinking", "thinking": {"a": 1}},
        {"type": "thinking", "thinking": ["a"], "signature": ""},
        {"type": "thinking", "thinking": "draft", "signature": ["a"]},
    ],
    ids=["dict-thinking", "list-thinking", "list-signature"],
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@REASONING_PLACEMENTS
@MALFORMED_THINKING
async def test_bedrock_converse_replays_redacted_thinking_once_beside_a_malformed_thinking_item(
    use_async: bool, placement: str, malformed: dict[str, object]
):
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_reasoning(
            placement, [{"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}, malformed], "hello"
        ),
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert result[1]["content"].count({"reasoningContent": {"redactedContent": _CONVERSE_REDACTED_DATA}}) == 1


@REASONING_PLACEMENTS
@MALFORMED_THINKING
def test_anthropic_messages_pt_replays_redacted_thinking_once_beside_a_malformed_thinking_item(
    placement: str, malformed: dict[str, object]
):
    redacted: Final = {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_reasoning(placement, [redacted, malformed], "hello"),
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assert result[1]["content"].count(redacted) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("drop_params", [False, True])
async def test_bedrock_converse_drops_a_cache_point_after_reasoning_only_under_drop_params(
    use_async: bool, drop_params: bool
):
    """Bedrock 400s "Cache point cannot be inserted after reasoning block", so drop_params drops the
    breakpoint and without it the request reaches Bedrock as sent."""
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "hello"},
            ],
        },
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock", drop_params=drop_params
        )
        if use_async
        else _bedrock_converse_messages_pt(
            messages=messages, model=model, llm_provider="bedrock", drop_params=drop_params
        )
    )

    assert ({"cachePoint": {"type": "default"}} in result[1]["content"]) is not drop_params


_SENT_REDACTED: Final = [{"reasoningContent": {"redactedContent": _CONVERSE_REDACTED_DATA}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("placement", ["thinking_blocks", "content"])
@pytest.mark.parametrize(
    "block, sent",
    [
        pytest.param({"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}, _SENT_REDACTED, id="native"),
        pytest.param(
            {"type": "redacted_thinking", "data": _CONVERSE_REDACTED_DATA}, _SENT_REDACTED, id="legacy-wrapped"
        ),
        pytest.param(
            {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_1")}, [], id="openai-redacted"
        ),
        pytest.param(
            {"type": "thinking", "thinking": "Plan.", "signature": encrypted_reasoning_signature("gAAAA_1")},
            [],
            id="openai-thinking",
        ),
    ],
)
async def test_bedrock_converse_replays_reasoning_to_claude_only_as_base64_of_claude_native_data(
    use_async: bool, placement: str, block: dict[str, str], sent: list[dict[str, dict[str, str]]]
):
    """Converse wants base64 of Claude's own ``data``, which the Anthropic API, Vertex, Bedrock Invoke and now
    Converse replies all hand out. Histories saved before Converse replies were decoded still hold it wrapped once.
    Claude cannot verify OpenAI encrypted reasoning from the Responses bridge, so Bedrock 400ed on it."""
    assistant_message: Final = (
        {"role": "assistant", "content": "hello", "thinking_blocks": [block]}
        if placement == "thinking_blocks"
        else {"role": "assistant", "content": [block, {"type": "text", "text": "hello"}]}
    )
    messages: Final = [{"role": "user", "content": "hi"}, assistant_message, {"role": "user", "content": "again"}]
    model: Final = "us.anthropic.claude-sonnet-4-6"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assistant_content: Final = next(m["content"] for m in result if m["role"] == "assistant")
    assert assistant_content == [*sent, {"text": "hello"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_never_replays_responses_api_encrypted_reasoning_to_openai_gpt(use_async: bool):
    """Only the redactedContent Converse itself returned goes back to GPT. Reasoning the Responses API encrypted
    for OpenAI reached Bedrock through the bridge and was never minted by it."""
    block: Final = {"type": "redacted_thinking", "data": encrypted_reasoning_signature("gAAAA_1")}
    messages: Final = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello", "thinking_blocks": [block]},
        {"role": "user", "content": "again"},
    ]
    model: Final = "us.openai.gpt-6-luna"

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert next(m["content"] for m in result if m["role"] == "assistant") == [{"text": "hello"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "model, final_text",
    [
        ("us.anthropic.claude-sonnet-4-6", "Leaves fall"),
        ("us.amazon.nova-pro-v1:0", "Leaves fall \n"),
        ("us.openai.gpt-6-luna", "Leaves fall \n"),
    ],
    ids=["claude", "nova", "gpt"],
)
async def test_bedrock_converse_strips_trailing_whitespace_from_a_final_assistant_turn_for_claude_only(
    use_async: bool, model: str, final_text: str
):
    """Claude on Converse 400s on a final assistant turn ending in whitespace, which a cut stream's prefill often has."""
    messages: Final = [
        {"role": "user", "content": "Write a haiku."},
        {"role": "assistant", "content": "Sure.  "},
        {"role": "user", "content": "About autumn."},
        {"role": "assistant", "content": "Leaves fall \n"},
    ]

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assert [m["content"] for m in result if m["role"] == "assistant"] == [
        [{"text": "Sure.  "}],
        [{"text": final_text}],
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_keeps_whitespace_between_text_blocks_of_a_final_claude_assistant_turn(
    use_async: bool,
):
    messages: Final = [
        {"role": "user", "content": "Write a haiku."},
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "Leaves fall "}, {"type": "text", "text": "softly \n"}],
        },
    ]

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model="us.anthropic.claude-sonnet-4-6", llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(
            messages=messages, model="us.anthropic.claude-sonnet-4-6", llm_provider="bedrock"
        )
    )

    assert result[-1]["content"] == [{"text": "Leaves fall "}, {"text": "softly"}]


def test_translate_thinking_blocks_keeps_dropping_redacted_data_when_called_the_old_way():
    """Outside callers that only pass the thinking blocks keep the old behavior, with no redactedContent sent."""
    assert BedrockConverseMessagesProcessor.translate_thinking_blocks_to_reasoning_content_blocks(
        [{"type": "redacted_thinking", "data": _CONVERSE_REDACTED_DATA}]
    ) == [{"reasoningContent": {"reasoningText": {"text": ""}}}]


@pytest.mark.parametrize("model", ["us.anthropic.claude-sonnet-4-6", "us.openai.gpt-6-luna"])
@pytest.mark.parametrize("data", ["", "  "])
def test_bedrock_converse_drops_redacted_thinking_with_blank_data(data: str, model: str):
    """Bedrock 400s on a blank redactedContent, so a redacted block with no payload is dropped, not sent."""
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [{"type": "redacted_thinking", "data": data}, {"type": "text", "text": "hello"}],
            "thinking_blocks": [{"type": "redacted_thinking", "data": data}],
        },
        {"role": "user", "content": "again"},
    ]

    result: Final = _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")

    assistant_content: Final = next(m["content"] for m in result if m["role"] == "assistant")
    assert assistant_content == [{"text": "hello"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("placement", ["thinking_blocks", "content"])
@pytest.mark.parametrize(
    "model",
    [
        "us.amazon.nova-pro-v1:0",
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "us.deepseek.r1-v1:0",
        "openai.gpt-oss-120b-1:0",
        "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123",
    ],
)
async def test_bedrock_converse_keeps_dropping_redacted_thinking_for_non_claude_targets(
    use_async: bool, placement: str, model: str
):
    """Only Claude takes redactedContent back. Any other Converse target 400s on it, so a Claude history replayed
    there (a Router fallback or a model switch) drops the redacted block and keeps the call working."""
    redacted: Final = {"type": "redacted_thinking", "data": _CONVERSE_REDACTED_DATA}
    assistant_message: Final = (
        {"role": "assistant", "content": "hello", "thinking_blocks": [redacted]}
        if placement == "thinking_blocks"
        else {"role": "assistant", "content": [redacted, {"type": "text", "text": "hello"}]}
    )
    messages: Final = [{"role": "user", "content": "hi"}, assistant_message, {"role": "user", "content": "again"}]

    result: Final = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages, model=model, llm_provider="bedrock"
        )
        if use_async
        else _bedrock_converse_messages_pt(messages=messages, model=model, llm_provider="bedrock")
    )

    assistant_content: Final = next(m["content"] for m in result if m["role"] == "assistant")
    assert assistant_content == [{"text": "hello"}]


CONVERSE_EMPTY_USER_MESSAGES: Final = pytest.mark.parametrize(
    "empty_user_message",
    [
        {"role": "user", "content": []},
        {"role": "user", "content": None},
        {"role": "user"},
        {"role": "user", "content": ""},
        {"role": "user", "content": [{"type": "text", "text": ""}]},
    ],
    ids=["empty-list", "null", "content-key-dropped", "empty-string", "empty-text-block"],
)

_CONVERSE_TOOL_CALL_TURN: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "tooluse_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
}


async def _converse(messages: Sequence[Mapping[str, object]], use_async: bool) -> Sequence[Mapping[str, object]]:
    model: Final = "us.anthropic.claude-opus-5-5"
    if use_async:
        return await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=list(messages), model=model, llm_provider="bedrock"
        )
    return _bedrock_converse_messages_pt(messages=list(messages), model=model, llm_provider="bedrock")


_HIDDEN_MODEL_ARN: Final = "arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123"


async def _converse_messages(
    messages: list[dict[str, object]],
    model: str,
    base_model: str | None,
    use_async: bool,
    assistant_continue_message: str | None = None,
    user_continue_message: ChatCompletionUserMessage | None = None,
) -> list[dict[str, object]]:
    return (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages=messages,
            model=model,
            llm_provider="bedrock",
            base_model=base_model,
            assistant_continue_message=assistant_continue_message,
            user_continue_message=user_continue_message,
        )
        if use_async
        else _bedrock_converse_messages_pt(
            messages=messages,
            model=model,
            llm_provider="bedrock",
            base_model=base_model,
            assistant_continue_message=assistant_continue_message,
            user_continue_message=user_continue_message,
        )
    )


def _assistant_with_thinking(placement: str, block: dict[str, object]) -> dict[str, object]:
    return (
        {"role": "assistant", "content": "hello", "thinking_blocks": [block]}
        if placement == "thinking_blocks"
        else {"role": "assistant", "content": [block, {"type": "text", "text": "hello"}]}
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@CONVERSE_EMPTY_USER_MESSAGES
async def test_bedrock_converse_keeps_an_empty_trailing_user_turn(
    use_async: bool, empty_user_message: Mapping[str, object]
) -> None:
    result: Final = await _converse(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, empty_user_message], use_async
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    assert result[-1]["content"] == [{"text": EMPTY_TEXT_PLACEHOLDER}]


_ANSWERED_HISTORY: Final[tuple[dict[str, object], ...]] = (
    {"role": "user", "content": "hi"},
    {"role": "assistant", "content": "hello"},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "blank_user_message",
    [
        {"role": "user", "content": "   "},
        {"role": "user", "content": [{"type": "text", "text": " \n"}]},
        {"role": "user", "content": [{"type": "guarded_text", "text": ""}]},
    ],
    ids=["whitespace-string", "whitespace-block", "empty-guarded-text"],
)
async def test_bedrock_converse_treats_a_blank_trailing_user_turn_as_empty(
    use_async: bool, blank_user_message: Mapping[str, object]
) -> None:
    result: Final = await _converse([*_ANSWERED_HISTORY, blank_user_message], use_async)

    assert result[-1] == {"role": "user", "content": [{"text": EMPTY_TEXT_PLACEHOLDER}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "model",
    ["us.amazon.nova-2-lite-v1:0", "us.anthropic.claude-sonnet-4-5-20250929-v1:0", _HIDDEN_MODEL_ARN],
    ids=["nova", "claude-with-prefill", "hidden-arn"],
)
@CONVERSE_EMPTY_USER_MESSAGES
async def test_bedrock_converse_adds_no_placeholder_for_a_model_that_is_not_known_to_refuse_a_prefill(
    use_async: bool, model: str, empty_user_message: dict[str, object]
) -> None:
    result: Final = await _converse_messages([*_ANSWERED_HISTORY, empty_user_message], model, None, use_async)

    assert [message["role"] for message in result] == ["user", "assistant"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_reads_a_hidden_arn_model_from_base_model_for_the_placeholder(use_async: bool) -> None:
    result: Final = await _converse_messages(
        [*_ANSWERED_HISTORY, {"role": "user", "content": None}],
        _HIDDEN_MODEL_ARN,
        "anthropic.claude-opus-5-5",
        use_async,
    )

    assert result[-1] == {"role": "user", "content": [{"text": EMPTY_TEXT_PLACEHOLDER}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("model", "turns"),
    [
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", (*_ANSWERED_HISTORY, {"role": "user", "content": "   "})),
        (
            "us.anthropic.claude-opus-5-5",
            (
                *_ANSWERED_HISTORY,
                {"role": "user", "content": "   "},
                {"role": "assistant", "content": "again"},
                {"role": "user", "content": "more"},
            ),
        ),
    ],
    ids=["model-with-prefill", "before-later-turns"],
)
async def test_bedrock_converse_leaves_a_whitespace_string_alone_unless_it_ends_a_request_that_needs_the_placeholder(
    use_async: bool, model: str, turns: Sequence[dict[str, object]]
) -> None:
    result: Final = await _converse_messages(list(turns), model, None, use_async)

    assert {"text": "   "} in result[2]["content"]
    assert not _carries_the_placeholder(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "marked_user_message",
    [
        {"role": "user", "content": "", "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": None, "cache_control": {"type": "ephemeral"}},
        {"role": "user", "content": [{"type": "text", "text": "", "cache_control": {"type": "ephemeral"}}]},
    ],
    ids=["empty-string", "null", "empty-text-block"],
)
async def test_bedrock_converse_keeps_the_cache_mark_of_an_empty_trailing_user_turn(
    use_async: bool, marked_user_message: Mapping[str, object]
) -> None:
    result: Final = await _converse([*_ANSWERED_HISTORY, marked_user_message], use_async)

    assert result[-1]["content"] == [{"text": EMPTY_TEXT_PLACEHOLDER}, {"cachePoint": {"type": "default"}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_prefers_a_user_continue_message_over_the_placeholder(use_async: bool) -> None:
    result: Final = await _converse_messages(
        [*_ANSWERED_HISTORY, {"role": "user", "content": "   "}],
        "us.anthropic.claude-opus-5-5",
        None,
        use_async,
        user_continue_message={"role": "user", "content": "go on"},
    )

    assert result[-1] == {"role": "user", "content": [{"text": "go on"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_lets_modify_params_continue_an_empty_trailing_user_turn(
    use_async: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "modify_params", True)

    result: Final = await _converse_messages(
        [*_ANSWERED_HISTORY, {"role": "user", "content": "   "}], "us.anthropic.claude-opus-5-5", None, use_async
    )

    assert result[-1] == {"role": "user", "content": [{"text": DEFAULT_USER_CONTINUE_MESSAGE["content"]}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "content",
    ["", "   ", [{"type": "text", "text": ""}]],
    ids=["empty-string", "whitespace-string", "empty-text-block"],
)
async def test_bedrock_converse_fills_a_blank_trailing_user_turn_under_a_guardrail(
    use_async: bool, content: object
) -> None:
    guarded: Final = litellm.AmazonConverseConfig._convert_consecutive_user_messages_to_guarded_text(
        [*_ANSWERED_HISTORY, {"role": "user", "content": content}],
        {"guardrailConfig": {"guardrailIdentifier": "guardrail", "guardrailVersion": "1"}},
    )

    result: Final = await _converse(guarded, use_async)

    assert result[-1] == {"role": "user", "content": [{"text": EMPTY_TEXT_PLACEHOLDER}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("empty_user_first", [True, False], ids=["empty-user-then-tool", "tool-then-empty-user"])
@CONVERSE_EMPTY_USER_MESSAGES
async def test_bedrock_converse_empty_user_message_beside_a_tool_result_keeps_the_tool_result_only(
    use_async: bool, empty_user_first: bool, empty_user_message: Mapping[str, object]
) -> None:
    tool_result: Final = {"role": "tool", "tool_call_id": "tooluse_1", "content": "ok"}
    result: Final = await _converse(
        [
            {"role": "user", "content": "hi"},
            _CONVERSE_TOOL_CALL_TURN,
            *((empty_user_message, tool_result) if empty_user_first else (tool_result, empty_user_message)),
        ],
        use_async,
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    assert [list(block) for block in result[-1]["content"]] == [["toolResult"]]


def _carries_the_placeholder(turns: Sequence[Mapping[str, object]]) -> bool:
    blocks: Final = chain.from_iterable(turn["content"] for turn in turns)
    return any(block.get("text") == EMPTY_TEXT_PLACEHOLDER for block in blocks)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@CONVERSE_EMPTY_USER_MESSAGES
async def test_bedrock_converse_adds_no_placeholder_for_an_empty_user_message_before_later_turns(
    use_async: bool, empty_user_message: Mapping[str, object]
) -> None:
    result: Final = await _converse(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            empty_user_message,
            {"role": "assistant", "content": "anything else?"},
            {"role": "user", "content": "no"},
        ],
        use_async,
    )

    assert not _carries_the_placeholder(result)
    assert result[-1] == {"role": "user", "content": [{"text": "no"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("tool_output", ["ok", ""], ids=["tool-output", "empty-tool-output"])
@CONVERSE_EMPTY_USER_MESSAGES
async def test_bedrock_converse_keeps_a_tool_result_right_after_its_tool_call_across_empty_turns(
    use_async: bool, tool_output: str, empty_user_message: Mapping[str, object]
) -> None:
    result: Final = await _converse(
        [
            {"role": "user", "content": "hi"},
            _CONVERSE_TOOL_CALL_TURN,
            empty_user_message,
            {"role": "assistant", "content": ""},
            {"role": "tool", "tool_call_id": "tooluse_1", "content": tool_output},
        ],
        use_async,
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    assert [list(block) for block in result[-1]["content"]] == [["toolResult"]]


_CONVERSE_UNSENDABLE_MEDIA_TURN: Final = {
    "role": "user",
    "content": [{"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "trailing_turns",
    [
        (_CONVERSE_UNSENDABLE_MEDIA_TURN,),
        ({"role": "user", "content": ""}, _CONVERSE_UNSENDABLE_MEDIA_TURN),
    ],
    ids=["media-only", "empty-then-media"],
)
async def test_bedrock_converse_does_not_call_a_media_only_user_turn_empty(
    use_async: bool, trailing_turns: tuple[Mapping[str, object], ...]
) -> None:
    result: Final = await _converse(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, *trailing_turns], use_async
    )

    assert not _carries_the_placeholder(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_adds_no_placeholder_before_a_leading_assistant_turn(use_async: bool) -> None:
    result: Final = await _converse(
        [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "hi"}], use_async
    )

    assert [message["role"] for message in result] == ["assistant", "user"]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("placement", ["thinking_blocks", "content"])
@pytest.mark.parametrize(
    "signature", ["claude-signature", encrypted_reasoning_signature("gAAAA_1")], ids=["claude", "encrypted"]
)
@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("converse/us.openai.gpt-6-luna", None),
        ("us.amazon.nova-pro-v1:0", None),
        ("us.amazon.nova-pro-v1:0", "anthropic.claude-sonnet-4-6"),
        (_HIDDEN_MODEL_ARN, "openai.gpt-oss-120b-1:0"),
    ],
)
async def test_bedrock_converse_drops_signed_thinking_for_a_known_non_claude_target(
    use_async: bool, placement: str, signature: str, model: str, base_model: str | None
):
    block: Final = {"type": "thinking", "thinking": "private plan", "signature": signature}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_thinking(placement, block),
        {"role": "user", "content": "again"},
    ]

    assert await _converse_messages(messages, model, base_model, use_async) == [
        {"role": "user", "content": [{"text": "hi"}]},
        {"role": "assistant", "content": [{"text": "hello"}]},
        {"role": "user", "content": [{"text": "again"}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("placement", ["thinking_blocks", "content"])
@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("us.anthropic.claude-sonnet-4-6", None),
        ("ca.anthropic.claude-haiku-5-5", None),
        ("converse/in.anthropic.claude-sonnet-5", None),
        ("claude-sonnet-4-6", None),
        (_HIDDEN_MODEL_ARN, None),
        (_HIDDEN_MODEL_ARN, "anthropic.claude-sonnet-4-6"),
    ],
)
async def test_bedrock_converse_keeps_signed_thinking_for_a_target_that_may_be_claude(
    use_async: bool, placement: str, model: str, base_model: str | None
):
    block: Final = {"type": "thinking", "thinking": "private plan", "signature": "claude-signature"}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_thinking(placement, block),
        {"role": "user", "content": "again"},
    ]

    result: Final = await _converse_messages(messages, model, base_model, use_async)

    assistant_content: Final = next(m["content"] for m in result if m["role"] == "assistant")
    assert assistant_content == [
        {"reasoningContent": {"reasoningText": {"text": "private plan", "signature": "claude-signature"}}},
        {"text": "hello"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_keeps_the_tool_call_when_dropping_signed_thinking(use_async: bool):
    messages: Final = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "private plan", "signature": "claude-signature"}],
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
    ]

    result: Final = await _converse_messages(messages, "converse/us.openai.gpt-6-luna", None, use_async)

    assert [m["role"] for m in result] == ["user", "assistant", "user"]
    assert [list(part) for part in result[1]["content"]] == [["toolUse"]]
    assert result[1]["content"][0]["toolUse"]["toolUseId"] == "call_1"


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    ("assistant_continue_message", "expected"),
    [
        (None, [{"role": "user", "content": [{"text": "hi"}, {"text": "again"}]}]),
        (
            "Please continue.",
            [
                {"role": "user", "content": [{"text": "hi"}]},
                {"role": "assistant", "content": [{"text": "Please continue."}]},
                {"role": "user", "content": [{"text": "again"}]},
            ],
        ),
    ],
    ids=["merged_into_one_user_turn", "split_by_the_continue_message"],
)
async def test_bedrock_converse_drops_a_turn_that_held_only_signed_thinking(
    use_async: bool, assistant_continue_message: str | None, expected: list[dict[str, object]]
):
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [{"type": "thinking", "thinking": "private plan", "signature": "claude-signature"}],
        },
        {"role": "user", "content": "again"},
    ]

    result: Final = await _converse_messages(
        messages, "converse/us.openai.gpt-6-luna", None, use_async, assistant_continue_message
    )

    assert result == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_drops_the_cache_point_of_a_dropped_signed_thinking_block(use_async: bool):
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "private plan",
                    "signature": "claude-signature",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {"role": "user", "content": "again"},
    ]

    result: Final = await _converse_messages(messages, "converse/us.amazon.nova-2-lite-v1:0", None, use_async)

    assert result == [{"role": "user", "content": [{"text": "hi"}, {"text": "again"}]}]


@pytest.mark.parametrize(
    "thinking_block",
    [
        {"type": "thinking", "thinking": "oss reasoning", "signature": None},
        {"type": "thinking", "thinking": "oss reasoning", "signature": ""},
        {"type": "thinking", "thinking": "oss reasoning"},
        {"type": "thinking", "thinking": "openai reasoning", "signature": "litellm_encrypted_reasoning:gAAAA"},
        {"type": "redacted_thinking", "data": "litellm_encrypted_reasoning:gAAAA"},
    ],
    ids=[
        "null_signature",
        "empty_signature",
        "missing_signature",
        "encrypted_reasoning_signature",
        "encrypted_reasoning_redacted_data",
    ],
)
def test_anthropic_messages_pt_drops_unsignable_thinking_block(thinking_block):
    """Open-source reasoning models (DeepSeek-R1, Qwen, etc.) emit thinking blocks
    with no Anthropic signature. Anthropic verifies the signature cryptographically,
    so replaying a null/empty/missing-signature thinking block is rejected with
    400 ... thinking.signature.str: Input should be a valid string.
    anthropic_messages_pt must drop the unsignable thinking block while preserving
    the assistant's answer text. Regression for LIT-4007.
    """
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": "2+2 equals 4.",
            "thinking_blocks": [thinking_block],
        },
        {"role": "user", "content": "Now what is 3+3?"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assistant = next(m for m in result if m["role"] == "assistant")
    content = assistant["content"]
    assert all(block.get("type") not in ("thinking", "redacted_thinking") for block in content), (
        f"unsignable thinking block must be dropped, got {content!r}"
    )
    assert any(block.get("type") == "text" and block.get("text") == "2+2 equals 4." for block in content), (
        f"assistant answer text must be preserved, got {content!r}"
    )


@REASONING_PLACEMENTS
@pytest.mark.parametrize("data", [_NATIVE_REDACTED_DATA, _CONVERSE_REDACTED_DATA], ids=["native", "legacy-wrapped"])
def test_anthropic_messages_pt_replays_redacted_thinking_as_claude_native_data(data: str, placement: str):
    """Histories saved from Converse before its replies were decoded hold the data base64-wrapped, and the
    Anthropic API, Vertex and Bedrock Invoke 400 on it with "Invalid `data` in `redacted_thinking` block".
    A redacted block in the content list, the shape the Anthropic SDK replays, used to be dropped."""
    signed: Final = {"type": "thinking", "thinking": "Let me look this up.", "signature": "sig-abc"}
    redacted: Final = {"type": "redacted_thinking", "data": data}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_reasoning(placement, [signed, redacted], "hello"),
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assert result[1] == {
        "role": "assistant",
        "content": [
            signed,
            {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA},
            {"type": "text", "text": "hello"},
        ],
    }


@SPLIT_REASONING
def test_anthropic_messages_pt_keeps_reasoning_order_across_content_and_thinking_blocks(
    in_content: Sequence[int], in_thinking_blocks: Sequence[int]
):
    """A thinking block only one of content and thinking_blocks carries goes back in its original place."""
    reasoning: Final = (
        {"type": "thinking", "thinking": "First.", "signature": "sig-1"},
        {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA},
        {"type": "thinking", "thinking": "Third.", "signature": "sig-3"},
    )
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_split_reasoning(reasoning, in_content, in_thinking_blocks, "hello"),
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assert result[1] == {"role": "assistant", "content": [*reasoning, {"type": "text", "text": "hello"}]}


@COPY_TEXT
def test_anthropic_messages_pt_sends_a_signed_block_once_when_thinking_blocks_holds_other_text(copy_text: str):
    signed: Final = {"type": "thinking", "thinking": "First.", "signature": "sig-1"}
    redacted: Final = {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}
    messages: Final = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [signed, redacted, {"type": "text", "text": "hello"}],
            "thinking_blocks": [{**signed, "thinking": copy_text}, redacted],
        },
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assert result[1] == {"role": "assistant", "content": [signed, redacted, {"type": "text", "text": "hello"}]}


def test_anthropic_messages_pt_sends_a_block_once_when_two_assistant_messages_carry_it():
    signed: Final = {"type": "thinking", "thinking": "Let me look this up.", "signature": "sig-abc"}
    redacted: Final = {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}

    result: Final = anthropic_messages_pt(
        messages=_block_split_across_assistant_messages([signed, redacted]),
        model="claude-sonnet-4-6",
        llm_provider="anthropic",
    )

    assert result[1] == {
        "role": "assistant",
        "content": [
            signed,
            redacted,
            {"type": "tool_use", "id": "tooluse_weather_1", "name": "get_weather", "input": {"city": "Paris"}},
        ],
    }


@REASONING_PLACEMENTS
@pytest.mark.parametrize("drop_params", [False, True])
def test_anthropic_messages_pt_drops_cache_control_from_thinking_blocks_only_under_drop_params(
    placement: str, drop_params: bool
):
    """Claude 400s "thinking.cache_control: Extra inputs are not permitted" on a thinking or redacted_thinking
    block, so drop_params drops the breakpoint and without it the request reaches Claude as sent. The streamed
    list-position `index` is LiteLLM's own field and never reaches Claude."""
    breakpoint_mark: Final = {"cache_control": {"type": "ephemeral"}}
    signed: Final = {"type": "thinking", "thinking": "Let me look this up.", "signature": "sig-abc"}
    redacted: Final = {"type": "redacted_thinking", "data": _NATIVE_REDACTED_DATA}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_reasoning(
            placement, [{**signed, **breakpoint_mark, "index": 0}, {**redacted, **breakpoint_mark, "index": 1}], "hello"
        ),
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(
        messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic", drop_params=drop_params
    )

    sent_reasoning: Final = (
        [signed, redacted] if drop_params else [{**signed, **breakpoint_mark}, {**redacted, **breakpoint_mark}]
    )
    assert result[1] == {"role": "assistant", "content": [*sent_reasoning, {"type": "text", "text": "hello"}]}


@REASONING_PLACEMENTS
@pytest.mark.parametrize("drop_params", [False, True])
@pytest.mark.parametrize("data", ["", "  ", None], ids=["empty", "whitespace", "null"])
def test_anthropic_messages_pt_drops_a_blank_redacted_thinking_block_only_under_drop_params(
    data: str | None, placement: str, drop_params: bool
):
    """Claude 400s "Invalid `data` in `redacted_thinking` block" on blank data, so drop_params drops the block
    and without it the request reaches Claude as sent."""
    blank: Final = {"type": "redacted_thinking", "data": data}
    messages: Final = [
        {"role": "user", "content": "hi"},
        _assistant_with_reasoning(placement, [blank], "hello"),
        {"role": "user", "content": "again"},
    ]

    result: Final = anthropic_messages_pt(
        messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic", drop_params=drop_params
    )

    sent_reasoning: Final = [] if drop_params else [blank]
    assert result[1] == {"role": "assistant", "content": [*sent_reasoning, {"type": "text", "text": "hello"}]}


def test_anthropic_messages_pt_keeps_signed_thinking_block():
    """A genuine Anthropic round-trip still holds its original signature, so that
    thinking block must be forwarded unchanged (we only drop unsignable blocks).
    Regression for LIT-4007.
    """
    signed_block = {
        "type": "thinking",
        "thinking": "genuine anthropic reasoning",
        "signature": "ErcBCkgIValidSignatureBytes",
    }
    messages = [
        {"role": "user", "content": "What is 2+2?"},
        {
            "role": "assistant",
            "content": "2+2 equals 4.",
            "thinking_blocks": [signed_block],
        },
        {"role": "user", "content": "Now what is 3+3?"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-sonnet-4-6", llm_provider="anthropic")

    assistant = next(m for m in result if m["role"] == "assistant")
    thinking_blocks = [b for b in assistant["content"] if b.get("type") == "thinking"]
    assert len(thinking_blocks) == 1
    assert thinking_blocks[0]["signature"] == "ErcBCkgIValidSignatureBytes"
    assert thinking_blocks[0]["thinking"] == "genuine anthropic reasoning"


@pytest.mark.parametrize("llm_provider", ("anthropic", "vertex_ai"))
def test_anthropic_messages_pt_converts_pdf_image_url_data_uri_to_document(llm_provider: str) -> None:
    pdf_data = "JVBERi0xLjQK"
    result: Final = anthropic_messages_pt(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize"},
                    {"type": "image_url", "image_url": {"url": f"data:application/pdf;base64,{pdf_data}"}},
                ],
            }
        ],
        model="claude-opus-5-5",
        llm_provider=llm_provider,
    )

    assert result[0]["content"][1] == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_data},
    }


@pytest.mark.parametrize("llm_provider", ("anthropic", "vertex_ai"))
def test_anthropic_messages_pt_uses_pdf_format_for_generic_mime_data_uri(llm_provider: str) -> None:
    pdf_data = "JVBERi0xLjQK"
    result: Final = anthropic_messages_pt(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:application/octet-stream;base64,{pdf_data}",
                            "format": "application/pdf",
                        },
                    },
                ],
            }
        ],
        model="claude-opus-5-5",
        llm_provider=llm_provider,
    )

    assert result[0]["content"][1] == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": pdf_data},
    }


@pytest.mark.parametrize(
    ("image_url", "expected_type"),
    (
        ({"url": "https://example.com/download?id=7", "format": "application/pdf"}, "document"),
        ({"url": "https://example.com/download?id=7", "format": "Application/PDF; charset=binary"}, "document"),
        ({"url": "https://example.com/files/report.pdf", "format": "image/png"}, "image"),
        ({"url": "https://example.com/pdf/photo.png"}, "image"),
        ({"url": "https://example.com/pdf/photo.png", "format": 5}, "image"),
        ({"url": "https://example.com/pdf/photo.png", "format": ["application/pdf"]}, "image"),
    ),
)
def test_anthropic_messages_pt_picks_block_type_for_https_image_url(
    image_url: dict[str, object], expected_type: str
) -> None:
    result: Final = anthropic_messages_pt(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize"},
                    {"type": "image_url", "image_url": image_url},
                ],
            }
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )

    assert result[0]["content"][1] == {
        "type": expected_type,
        "source": {"type": "url", "url": image_url["url"]},
    }


@pytest.mark.parametrize(
    "image_url",
    (
        {"url": "data:Application/PDF;base64,JVBERi0xLjQK"},
        {"url": "data:application/x-pdf;base64,JVBERi0xLjQK"},
        {"url": "data:application/octet-stream;base64,JVBERi0xLjQK", "format": "application/pdf; charset=binary"},
    ),
)
def test_anthropic_messages_pt_normalizes_a_pdf_media_type_with_case_or_parameters(
    image_url: dict[str, str],
) -> None:
    result: Final = anthropic_messages_pt(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "summarize"},
                    {"type": "image_url", "image_url": image_url},
                ],
            }
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )

    assert result[0]["content"][1] == {
        "type": "document",
        "source": {"type": "base64", "media_type": "application/pdf", "data": "JVBERi0xLjQK"},
    }


def test_anthropic_messages_pt_keeps_png_image_url_as_image() -> None:
    image_data = "iVBORw0KGgo="
    result: Final = anthropic_messages_pt(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": f"data:image/png;base64,{image_data}"},
                ],
            }
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )

    assert result[0]["content"][1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": image_data},
    }


EMPTY_USER_MESSAGES: Final = pytest.mark.parametrize(
    "empty_user_message",
    [{"role": "user", "content": None}, {"role": "user", "content": []}, {"role": "user"}],
    ids=["null", "empty-list", "content-key-dropped"],
)

Message: TypeAlias = Mapping[str, object]


def _convert(messages: Sequence[Message]) -> Sequence[Message]:
    return anthropic_messages_pt(messages=list(messages), model="claude-opus-5", llm_provider="vertex_ai")


@EMPTY_USER_MESSAGES
def test_anthropic_messages_pt_preserves_trailing_user_message_with_empty_content(empty_user_message: Message) -> None:
    result: Final = _convert(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            empty_user_message,
        ]
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    assert result[-1]["content"] == [{"type": "text", "text": EMPTY_TEXT_PLACEHOLDER}]


@EMPTY_USER_MESSAGES
@pytest.mark.parametrize(
    "cache_control", [{}, {"cache_control": {"type": "ephemeral"}}], ids=["no-cache-control", "with-cache-control"]
)
def test_anthropic_messages_pt_empty_user_message_beside_tool_result_keeps_tool_result_only(
    empty_user_message: Message, cache_control: Message
) -> None:
    result: Final = _convert(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            },
            {**empty_user_message, **cache_control},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"},
        ]
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    assert [block["type"] for block in result[-1]["content"]] == ["tool_result"]


@EMPTY_USER_MESSAGES
def test_anthropic_messages_pt_empty_user_message_keeps_cache_control_like_an_empty_string(
    empty_user_message: Message,
) -> None:
    def last_turn(last_user_message: Message) -> Message:
        return _convert(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {**last_user_message, "cache_control": {"type": "ephemeral"}},
            ]
        )[-1]

    assert last_turn(empty_user_message)["content"][0]["cache_control"] == {"type": "ephemeral"}
    assert last_turn(empty_user_message) == last_turn({"role": "user", "content": ""})


TOOL_CALL_AND_RESULT: Final[tuple[Message, ...]] = (
    {"role": "user", "content": "hi"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "toolu_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
    },
    {"role": "tool", "tool_call_id": "toolu_1", "content": "ok"},
)


@EMPTY_USER_MESSAGES
@pytest.mark.parametrize(
    "messages_before",
    [
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "q"},
        ],
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}, {"role": "user", "content": []}],
        TOOL_CALL_AND_RESULT,
    ],
    ids=["after-user-text", "after-another-empty-message", "after-tool-result"],
)
def test_anthropic_messages_pt_empty_user_message_beside_other_content_sends_nothing_extra(
    empty_user_message: Message, messages_before: Sequence[Message]
) -> None:
    assert _convert([*messages_before, empty_user_message]) == _convert(messages_before)


@EMPTY_USER_MESSAGES
def test_anthropic_messages_pt_empty_user_message_with_cache_control_after_text_keeps_its_breakpoint(
    empty_user_message: Message,
) -> None:
    def last_turn(last_user_message: Message) -> Message:
        return _convert(
            [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "long document"},
                {**last_user_message, "cache_control": {"type": "ephemeral"}},
            ]
        )[-1]

    assert last_turn(empty_user_message)["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert last_turn(empty_user_message) == last_turn({"role": "user", "content": ""})


def test_anthropic_messages_pt_keeps_every_breakpoint_of_a_long_run_of_empty_user_messages() -> None:
    result: Final = _convert(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            *[{"role": "user", "content": [], "cache_control": {"type": "ephemeral"}}] * 10_000,
        ]
    )

    assert (
        result[-1]["content"]
        == [{"type": "text", "text": EMPTY_TEXT_PLACEHOLDER, "cache_control": {"type": "ephemeral"}}] * 10_000
    )


def test_convert_to_azure_openai_messages():
    """Test coverting image_url to azure_openai spec"""

    from typing import List

    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_azure_openai_messages,
    )
    from litellm.types.llms.openai import AllMessageValues

    input: List[AllMessageValues] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": "www.mock.com"},
            ],
        }
    ]

    expected_content = [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "www.mock.com"}},
    ]

    output = convert_to_azure_openai_messages(input)

    content = output[0].get("content")
    assert content == expected_content


def test_convert_to_azure_openai_messages_strips_litellm_format_from_file_and_image():
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_azure_openai_messages,
    )
    from litellm.types.llms.openai import AllMessageValues

    input: list[AllMessageValues] = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {"file_id": "assistant-xyz", "format": "application/pdf"},
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "https://x/y.png", "format": "image/png"},
                },
            ],
        }
    ]

    output = convert_to_azure_openai_messages(input)

    content = output[0].get("content")
    assert content[0]["file"] == {"file_id": "assistant-xyz"}
    assert content[1]["image_url"] == {"url": "https://x/y.png"}


def test_bedrock_validate_format_image_or_video():
    """Test the validate_format method for images, videos, and documents"""

    # Test valid image formats
    valid_image_formats = ["png", "jpeg", "gif", "webp"]
    for format in valid_image_formats:
        result = BedrockImageProcessor.validate_format(f"image/{format}", format)
        assert result == format, f"Expected {format}, got {result}"

    # Test valid video formats
    valid_video_formats = [
        "mp4",
        "mov",
        "mkv",
        "webm",
        "flv",
        "mpeg",
        "mpg",
        "wmv",
        "3gp",
    ]
    for format in valid_video_formats:
        result = BedrockImageProcessor.validate_format(f"video/{format}", format)
        assert result == format, f"Expected {format}, got {result}"

    # Test valid document formats
    valid_document_formats = {
        "application/pdf": "pdf",
        "text/csv": "csv",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    }
    for mime, expected in valid_document_formats.items():
        print("testing mime", mime, "expected", expected)
        result = BedrockImageProcessor.validate_format(mime, mime.split("/")[1])
        assert result == expected, f"Expected {expected}, got {result}"


def test_bedrock_get_document_format_fallback_mimes():
    """
    Test the _get_document_format method with fallback MIME types for DOCX and XLSX.

    This tests the fallback mechanism when mimetypes.guess_all_extensions returns empty results,
    which can happen in Docker containers where mimetypes depends on OS-installed MIME types.
    """

    # Test DOCX fallback
    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    supported_formats = ["pdf", "docx", "xlsx", "csv"]

    # Mock mimetypes.guess_all_extensions to return empty list (simulating Docker container scenario)
    with patch("mimetypes.guess_all_extensions", return_value=[]):
        result = BedrockImageProcessor._get_document_format(
            mime_type=docx_mime, supported_doc_formats=supported_formats
        )
        assert result == "docx", f"Expected 'docx', got '{result}'"

    # Test XLSX fallback
    xlsx_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    with patch("mimetypes.guess_all_extensions", return_value=[]):
        result = BedrockImageProcessor._get_document_format(
            mime_type=xlsx_mime, supported_doc_formats=supported_formats
        )
        assert result == "xlsx", f"Expected 'xlsx', got '{result}'"


def test_bedrock_get_document_format_mimetypes_success():
    """
    Test the _get_document_format method when mimetypes.guess_all_extensions works normally.
    """
    docx_mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    supported_formats = ["pdf", "docx", "xlsx", "csv"]

    # Test normal mimetypes behavior (should not hit fallback)
    result = BedrockImageProcessor._get_document_format(mime_type=docx_mime, supported_doc_formats=supported_formats)
    assert result == "docx", f"Expected 'docx', got '{result}'"


# def test_ollama_pt_consecutive_system_messages():
#     """Test handling consecutive system messages"""
#     messages = [
#         {"role": "user", "content": "Hello"},
#         {"role": "system", "content": "You are a helpful assistant"},
#         {"role": "system", "content": "Be concise and polite"},
#         {"role": "assistant", "content": "How can I help you?"}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     # Consecutive system messages should be merged
#     expected_prompt = "### User:\nHello\n\n### System:\nYou are a helpful assistantBe concise and polite\n\n### Assistant:\nHow can I help you?\n\n"
#     assert result == expected_prompt

# def test_ollama_pt_consecutive_assistant_messages():
#     """Test handling consecutive assistant messages"""
#     messages = [
#         {"role": "user", "content": "Hello"},
#         {"role": "assistant", "content": "Hi there!"},
#         {"role": "assistant", "content": "How can I help you?"},
#         {"role": "user", "content": "Tell me a joke"}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     # Consecutive assistant messages should be merged
#     expected_prompt = "### User:\nHello\n\n### Assistant:\nHi there!How can I help you?\n\n### User:\nTell me a joke\n\n"
#     assert result["prompt"] == expected_prompt

# def test_ollama_pt_with_image_urls_as_strings():
#     """Test handling messages with image URLs as strings"""
#     messages = [
#         {"role": "user", "content": [
#             {"type": "text", "text": "What's in this image?"},
#             {"type": "image_url", "image_url": "http://example.com/image.jpg"}
#         ]},
#         {"role": "assistant", "content": "That's a cat."}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     expected_prompt = "### User:\nWhat's in this image?\n\n### Assistant:\nThat's a cat.\n\n"
#     assert result["prompt"] == expected_prompt
#     assert result["images"] == ["http://example.com/image.jpg"]

# def test_ollama_pt_with_image_urls_as_dicts():
#     """Test handling messages with image URLs as dictionaries"""
#     messages = [
#         {"role": "user", "content": [
#             {"type": "text", "text": "What's in this image?"},
#             {"type": "image_url", "image_url": {"url": "http://example.com/image.jpg"}}
#         ]},
#         {"role": "assistant", "content": "That's a cat."}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     expected_prompt = "### User:\nWhat's in this image?\n\n### Assistant:\nThat's a cat.\n\n"
#     assert result["prompt"] == expected_prompt
#     assert result["images"] == ["http://example.com/image.jpg"]

# def test_ollama_pt_with_tool_calls():
#     """Test handling messages with tool calls"""
#     messages = [
#         {"role": "user", "content": "What's the weather in San Francisco?"},
#         {"role": "assistant", "content": "I'll check the weather for you.",
#          "tool_calls": [
#              {
#                  "id": "call_123",
#                  "type": "function",
#                  "function": {
#                      "name": "get_weather",
#                      "arguments": json.dumps({"location": "San Francisco"})
#                  }
#              }
#          ]
#         },
#         {"role": "tool", "content": "Sunny, 72°F"}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     # Check if tool call is included in the prompt
#     assert "### User:\nWhat's the weather in San Francisco?" in result["prompt"]
#     assert "### Assistant:\nI'll check the weather for you.Tool Calls:" in result["prompt"]
#     assert "get_weather" in result["prompt"]
#     assert "San Francisco" in result["prompt"]
#     assert "### User:\nSunny, 72°F\n\n" in result["prompt"]

# def test_ollama_pt_error_handling():
#     """Test error handling for invalid messages"""
#     messages = [
#         {"role": "invalid_role", "content": "This is an invalid role"}
#     ]

#     with pytest.raises(litellm.BadRequestError) as excinfo:
#         ollama_pt(model="llama2", messages=messages)

#     assert BAD_MESSAGE_ERROR_STR in str(excinfo.value)

# def test_ollama_pt_empty_messages():
#     """Test with empty messages list"""
#     messages = []

#     result = ollama_pt(model="llama2", messages=messages)

#     assert result["prompt"] == ""
#     assert result["images"] == []

# def test_ollama_pt_with_tool_message_content():
#     """Test handling tool message content"""
#     messages = [
#         {"role": "user", "content": "Tell me a joke"},
#         {"role": "assistant", "content": "Why did the chicken cross the road?"},
#         {"role": "user", "content": "Why?"},
#         {"role": "assistant", "content": "To get to the other side!"},
#         {"role": "tool", "content": "Joke rating: 5/10"}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     assert "### User:\nTell me a joke" in result["prompt"]
#     assert "### Assistant:\nWhy did the chicken cross the road?" in result["prompt"]
#     assert "### User:\nWhy?" in result["prompt"]
#     assert "### Assistant:\nTo get to the other side!" in result["prompt"]
#     assert "### User:\nJoke rating: 5/10\n\n" in result["prompt"]

# def test_ollama_pt_with_function_message():
#     """Test handling function messages (treated as user message type)"""
#     messages = [
#         {"role": "user", "content": "What's 2+2?"},
#         {"role": "function", "content": "The result is 4"},
#         {"role": "assistant", "content": "The answer is 4."}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     assert "### User:\nWhat's 2+2?The result is 4\n\n" in result["prompt"]
#     assert "### Assistant:\nThe answer is 4.\n\n" in result["prompt"]

# def test_ollama_pt_with_multiple_images():
#     """Test handling multiple images in a message"""
#     messages = [
#         {"role": "user", "content": [
#             {"type": "text", "text": "Compare these images:"},
#             {"type": "image_url", "image_url": "http://example.com/image1.jpg"},
#             {"type": "image_url", "image_url": "http://example.com/image2.jpg"}
#         ]},
#         {"role": "assistant", "content": "Both images show cats, but different breeds."}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     expected_prompt = "### User:\nCompare these images:\n\n### Assistant:\nBoth images show cats, but different breeds.\n\n"
#     assert result["prompt"] == expected_prompt
#     assert result["images"] == ["http://example.com/image1.jpg", "http://example.com/image2.jpg"]

# def test_ollama_pt_mixed_content_types():
#     """Test handling a mix of string and list content types"""
#     messages = [
#         {"role": "user", "content": "Hello"},
#         {"role": "assistant", "content": "Hi there!"},
#         {"role": "user", "content": [
#             {"type": "text", "text": "Look at this:"},
#             {"type": "image_url", "image_url": "http://example.com/image.jpg"}
#         ]},
#         {"role": "system", "content": "Be helpful"},
#         {"role": "assistant", "content": "I see a cat in the image."}
#     ]

#     result = ollama_pt(model="llama2", messages=messages)

#     assert "### User:\nHello\n\n" in result["prompt"]
#     assert "### Assistant:\nHi there!\n\n" in result["prompt"]
#     assert "### User:\nLook at this:\n\n" in result["prompt"]
#     assert "### System:\nBe helpful\n\n" in result["prompt"]
#     assert "### Assistant:\nI see a cat in the image.\n\n" in result["prompt"]
#     assert result["images"] == ["http://example.com/image.jpg"]


@pytest.mark.parametrize(
    "function",
    [{"name": "list_directory", "arguments": ""}, {"name": "list_directory"}],
    ids=["empty_string_arguments", "missing_arguments"],
)
@pytest.mark.parametrize("legacy_function_call", [False, True], ids=["tool_calls", "function_call"])
def test_convert_to_gemini_tool_call_invoke_sends_empty_args_for_a_call_without_arguments(
    function: dict[str, str], legacy_function_call: bool
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    message: Final = (
        {"role": "assistant", "content": None, "function_call": function}
        if legacy_function_call
        else {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": function}],
        }
    )
    parts: Final = convert_to_gemini_tool_call_invoke(message)
    assert [part["function_call"] for part in parts] == [{"name": "list_directory", "args": {}}]


@pytest.mark.parametrize(
    "arguments, expected_args",
    [
        (None, {}),
        ('{"location": "Boston"', {"location": "Boston"}),
        (b'{"location": "Boston"}', {"location": "Boston"}),
    ],
    ids=["null_arguments", "truncated_arguments", "bytes_arguments"],
)
def test_convert_to_gemini_tool_call_invoke_tolerates_null_truncated_and_bytes_arguments(
    arguments: str | bytes | None, expected_args: dict[str, str]
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    message: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": arguments},
            }
        ],
    }
    parts: Final = convert_to_gemini_tool_call_invoke(message)
    assert len(parts) == 1
    assert parts[0]["function_call"]["name"] == "get_weather"
    assert parts[0]["function_call"]["args"] == expected_args


@pytest.mark.parametrize(
    "arguments",
    [{"location": "Boston"}, ["Boston"], 5, False],
    ids=["object", "list", "number", "false"],
)
def test_convert_to_gemini_tool_call_invoke_rejects_arguments_that_are_not_a_json_string(
    arguments: dict[str, str] | list[str] | int | bool,
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    message: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": arguments},
            }
        ],
    }
    with pytest.raises(litellm.BadRequestError, match="must be a JSON string"):
        convert_to_gemini_tool_call_invoke(message)


@pytest.mark.parametrize("arguments", ['["Boston"]', '"Boston"', "5"], ids=["list", "string", "number"])
def test_convert_to_gemini_tool_call_invoke_rejects_json_text_that_is_not_an_object(arguments: str) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    message: Final = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": arguments},
            }
        ],
    }
    with pytest.raises(litellm.BadRequestError, match="must be a JSON object"):
        convert_to_gemini_tool_call_invoke(message)


@pytest.mark.parametrize(
    "arguments",
    [{"location": "Boston"}, ["Boston"], '["Boston"]', "not json"],
    ids=["object", "list", "json_list_text", "not_json"],
)
@pytest.mark.parametrize("shape", ["tool_calls", "function_call"])
def test_convert_to_gemini_tool_call_invoke_drops_unusable_arguments_under_drop_params(
    arguments: object, shape: str
) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_invoke,
    )

    function: Final = {"name": "get_weather", "arguments": arguments}
    message: Final = (
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call_1", "type": "function", "function": function}],
        }
        if shape == "tool_calls"
        else {"role": "assistant", "content": None, "function_call": function}
    )
    parts: Final = convert_to_gemini_tool_call_invoke(message, drop_params=True)
    assert parts == [{"function_call": {"name": "get_weather", "args": {}}}]


@pytest.mark.asyncio
async def test_bedrock_process_image_async_factory():
    """
    Test that the _process_image_async_factory method handles image input correctly
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        BedrockImageProcessor,
    )

    image_url = "data:application/pdf; qs=0.001;base64,JVBERi0xLjQKJcOkw7zDtsOfCjIgMCBvYmoKPDwvTGVuZ3RoIDMgMCBSL0ZpbHRlci9GbGF0ZURlY29kZT4"

    content_block = await BedrockImageProcessor.process_image_async(image_url=image_url, format=None)

    assert content_block["document"]["format"] == "pdf"
    assert content_block["document"]["source"] == {"bytes": image_url.partition("base64,")[2]}


@pytest.mark.parametrize(
    ("image_url", "reason"),
    [
        ("data:text/plain;base64,QUJD,REVG", "cannot read this base64 data URL"),
        ("data:image/png;base64", "cannot read this base64 data URL"),
        (
            "data:text/plain;base64,TGluZSAx... (litellm_truncated skipped 9 chars. Full, untruncated data) ...IGVuZA==",
            "cut to the MAX_STRING_LENGTH_PROMPT_IN_DB limit",
        ),
        (
            "data:image/png;base64,iVBORw0KGgo... (litellm_truncated skipped 4096 chars.) ...RU5ErkJggg==",
            "cut to the MAX_STRING_LENGTH_PROMPT_IN_DB limit",
        ),
    ],
    ids=["comma_inside_the_data", "no_comma", "stored_cut", "stored_cut_with_one_comma"],
)
def test_bedrock_converse_answers_400_for_a_base64_data_url_it_cannot_split(image_url: str, reason: str):
    with respx.mock(assert_all_called=False) as router:
        bedrock: Final = router.post(url__regex=r"https://bedrock-runtime\..*").mock(
            return_value=httpx.Response(200, json={})
        )
        with pytest.raises(litellm.BadRequestError, match=reason) as refusal:
            litellm.completion(
                model="bedrock/converse/us.anthropic.claude-sonnet-5-6",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "What does this say?"},
                            {"type": "image_url", "image_url": {"url": image_url}},
                        ],
                    }
                ],
                aws_access_key_id="test-access-key-id",
                aws_secret_access_key="test-secret-access-key",
                aws_region_name="us-east-1",
                num_retries=0,
            )

    assert refusal.value.status_code == 400
    assert not bedrock.called


def test_bedrock_converse_fetches_an_image_link_whose_path_says_base64(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(litellm, "user_url_validation", False)
    png: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    converse_answer: Final = {
        "output": {"message": {"role": "assistant", "content": [{"text": "A logo."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    with respx.mock(assert_all_called=False) as router:
        image: Final = router.get("https://cdn.example.com/base64/logo.png").mock(
            return_value=httpx.Response(200, content=png, headers={"content-type": "image/png"})
        )
        bedrock: Final = router.post(url__regex=r"https://bedrock-runtime\..*").mock(
            return_value=httpx.Response(200, json=converse_answer)
        )
        litellm.completion(
            model="bedrock/converse/us.anthropic.claude-sonnet-5-6",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What does this show?"},
                        {"type": "image_url", "image_url": {"url": "https://cdn.example.com/base64/logo.png"}},
                    ],
                }
            ],
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret-access-key",
            aws_region_name="us-east-1",
            num_retries=0,
        )

    assert image.called
    assert base64.b64encode(png).decode() in bedrock.calls.last.request.content.decode()


def test_bedrock_converse_reads_a_data_url_whose_parameters_name_a_link():
    png: Final = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    converse_answer: Final = {
        "output": {"message": {"role": "assistant", "content": [{"text": "A dot."}]}},
        "stopReason": "end_turn",
        "usage": {"inputTokens": 5, "outputTokens": 2, "totalTokens": 7},
    }
    data_url: Final = "data:image/png;src=https://cdn.example.com/dot.png;base64," + base64.b64encode(png).decode()
    with respx.mock(assert_all_called=False) as router:
        link: Final = router.get(url__regex=r"https://cdn\.example\.com/.*").mock(return_value=httpx.Response(404))
        bedrock: Final = router.post(url__regex=r"https://bedrock-runtime\..*").mock(
            return_value=httpx.Response(200, json=converse_answer)
        )
        litellm.completion(
            model="bedrock/converse/us.anthropic.claude-sonnet-5-6",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What does this show?"},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
            aws_access_key_id="test-access-key-id",
            aws_secret_access_key="test-secret-access-key",
            aws_region_name="us-east-1",
            num_retries=0,
        )

    assert not link.called
    assert base64.b64encode(png).decode() in bedrock.calls.last.request.content.decode()


def test_unpack_defs_resolves_nested_ref_inside_anyof_items():
    """Ensure unpack_defs correctly resolves $ref inside items within anyOf (Issue #11372)."""
    from litellm.litellm_core_utils.prompt_templates.common_utils import unpack_defs

    # Define a minimal schema reproducing the bug scenario
    schema = {
        "type": "object",
        "properties": {
            "vatAmounts": {
                "anyOf": [
                    {  # List of VatAmount
                        "type": "array",
                        "items": {"$ref": "#/$defs/VatAmount"},
                    },
                    {"type": "null"},
                ],
                "title": "Vat Amounts",
            }
        },
        "$defs": {
            "VatAmount": {
                "type": "object",
                "properties": {
                    "vatRate": {"type": "number"},
                    "vatAmount": {"type": "number"},
                },
                "required": ["vatRate", "vatAmount"],
                "title": "VatAmount",
            }
        },
    }

    # Perform unpacking
    unpack_defs(schema, schema["$defs"])

    # Extract the items schema after unpacking
    items_schema = schema["properties"]["vatAmounts"]["anyOf"][0]["items"]

    # Assertions: items_schema should now be the resolved object, not an empty dict
    assert isinstance(items_schema, dict), "Items schema should be a dict after unpacking"
    assert items_schema.get("type") == "object"
    # Ensure essential properties are present
    assert set(items_schema.get("properties", {}).keys()) == {"vatRate", "vatAmount"}


def test_convert_gemini_messages():
    """
    Handle 'content' not being present in the message - https://github.com/BerriAI/litellm/issues/13169
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_result,
    )
    from litellm.types.llms.openai import ChatCompletionToolMessage

    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_d5b2e3fe-d2c0-451d-b034-cf4fbb22e66c",
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_d5b2e3fe-d2c0-451d-b034-cf4fbb22e66c",
                "type": "function",
                "index": 0,
                "function": {"name": "tool_MAX_Data__get_issues", "arguments": "{}"},
            }
        ],
    }

    convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )


def test_convert_gemini_tool_call_result_with_image_url():
    """
    Test that image_url content type in tool results is handled correctly for Gemini.
    Fixes: https://github.com/BerriAI/litellm/issues/18187
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_gemini_tool_call_result,
    )
    from litellm.types.llms.openai import ChatCompletionToolMessage

    # Test with string image_url format
    message_str_format = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_123",
        content=[{"type": "image_url", "image_url": "data:image/jpeg;base64,/9j/4AAQ"}],
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
                "index": 0,
                "function": {"name": "get_image", "arguments": "{}"},
            }
        ],
    }

    result = convert_to_gemini_tool_call_result(
        message=message_str_format,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result)
    assert len(inline_parts) == 1

    # Test with dict image_url format (OpenAI standard)
    message_dict_format = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_456",
        content=[
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ"},
            }
        ],
    )
    last_message_with_tool_calls["tool_calls"][0]["id"] = "call_456"

    result2 = convert_to_gemini_tool_call_result(
        message=message_dict_format,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result2)
    assert len(inline_parts) == 1


@pytest.mark.parametrize(
    ("content", "mime_type"),
    [
        ({"type": "input_audio", "input_audio": {"data": "c291bmQ=", "format": "flac"}}, "audio/flac"),
        ({"type": "input_audio", "input_audio": {"data": "c291bmQ=", "format": "audio/flac"}}, "audio/flac"),
        (
            {"type": "file", "file": {"file_data": "c291bmQ=", "file_id": "opaque-id", "format": "audio/wav"}},
            "audio/wav",
        ),
        ({"type": "file", "file": {"file_data": "c291bmQ=", "format": "application/pdf"}}, "application/pdf"),
        (
            {
                "type": "input_file",
                "file_data": "data:application/pdf;base64,c291bmQ=",
                "file": {"filename": "report.pdf"},
            },
            "application/pdf",
        ),
        (
            {"type": "input_file", "file_data": "data:video/mp4;base64,c291bmQ=", "file_id": "gs://bucket/media"},
            "video/mp4",
        ),
        (
            {
                "type": "file",
                "file": {"file_data": "data:application/octet-stream;base64,c291bmQ=", "format": "audio/wav"},
            },
            "audio/wav",
        ),
        (
            {
                "type": "image_url",
                "image_url": {"url": "data:application/octet-stream;base64,c291bmQ=", "format": "image/png"},
            },
            "image/png",
        ),
    ],
)
def test_gemini_tool_media_preserves_inline_payload_precedence_and_mime(
    content: Mapping[str, object], mime_type: str
) -> None:
    message: Final = cast(  # cast-ok: exercise canonical and Responses tool-content representations
        ChatCompletionToolMessage,
        {"role": "tool", "name": "get_media", "content": [{"type": "text", "text": '{"ok":true}'}, content]},
    )
    with respx.mock:
        result: Final = convert_to_gemini_tool_call_result(message, None, custom_llm_provider="vertex_ai")

    # Nested inlineData contract checked 2026-10-26: https://ai.google.dev/api/generate-content#FunctionResponsePart
    assert result == [
        {
            "function_response": {
                "name": "get_media",
                "response": {"ok": True},
                "parts": [{"inline_data": {"data": "c291bmQ=", "mime_type": mime_type}}],
            }
        }
    ]


@pytest.mark.parametrize(
    ("inline_data", "reference"), [(None, "https://example.com/image.png"), ("", "gs://bucket/image.png")]
)
def test_gemini_tool_media_keeps_vertex_reference_when_inline_data_is_absent(
    inline_data: object,
    reference: str,
) -> None:
    file: Final = {"file_id": reference, "file_data": inline_data, "format": "image/png"}
    message: Final = cast(  # cast-ok: exercise missing and malformed optional runtime file_data values
        ChatCompletionToolMessage,
        {"role": "tool", "name": "get_media", "content": [{"type": "file", "file": file}]},
    )

    with respx.mock:
        delivered: Final = convert_to_gemini_tool_call_result(message, None, custom_llm_provider="vertex_ai")

    assert delivered == [
        {
            "function_response": {
                "name": "get_media",
                "response": {"content": ""},
                "parts": [{"file_data": {"file_uri": reference, "mime_type": "image/png"}}],
            }
        }
    ]


def test_gemini_tool_media_fetch_failure_preserves_tool_text() -> None:
    message: Final = ChatCompletionToolMessage(
        role="tool",
        name="lookup",
        content=[
            {"type": "text", "text": '{"ok":true}'},
            {"type": "image_url", "image_url": {"url": "https://8.8.8.8/unavailable.png"}},
        ],
    )
    with respx.mock as router:
        router.get("https://8.8.8.8/unavailable.png").respond(404)
        result: Final = convert_to_gemini_tool_call_result(message, None, custom_llm_provider="gemini")
    assert result == {"function_response": {"name": "lookup", "response": {"ok": True}}}


def _tool_result_with(part: Mapping[str, object]) -> ChatCompletionToolMessage:
    return cast(
        ChatCompletionToolMessage,
        {"role": "tool", "name": "find_clip", "content": [{"type": "text", "text": '{"ok":true}'}, part]},
    )


_MISSING_VIDEO_URL: Final = f"https://8.8.8.8/{uuid.uuid4()}.mp4"


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
@pytest.mark.parametrize(
    "video_url",
    [
        pytest.param(_MISSING_VIDEO_URL, id="link-answering-404"),
        pytest.param("data:video/mp4;base64", id="data-url-without-data"),
    ],
)
def test_gemini_tool_result_video_that_fails_to_download_is_a_bad_request_unless_drop_params(
    custom_llm_provider: str, video_url: str
) -> None:
    message: Final = _tool_result_with({"type": "video_url", "video_url": {"url": video_url}})

    with respx.mock(assert_all_called=False) as router:
        router.get(_MISSING_VIDEO_URL).respond(404)
        with pytest.raises(litellm.BadRequestError, match="Could not download the video in a tool result") as excinfo:
            convert_to_gemini_tool_call_result(message, None, custom_llm_provider=custom_llm_provider)
        dropped: Final = convert_to_gemini_tool_call_result(
            message, None, custom_llm_provider=custom_llm_provider, drop_params=True
        )

    assert excinfo.value.llm_provider == custom_llm_provider
    assert dropped == {"function_response": {"name": "find_clip", "response": {"ok": True}}}


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_failed_tool_result_video_download_keeps_its_signed_link_out_of_the_error(custom_llm_provider: str) -> None:
    signature: Final = uuid.uuid4().hex
    signed_url: Final = f"https://8.8.8.8/{uuid.uuid4()}.mp4?X-Goog-Signature={signature}"
    message: Final = _tool_result_with({"type": "video_url", "video_url": {"url": signed_url}})

    with respx.mock as router:
        router.get(signed_url).respond(404)
        with pytest.raises(litellm.BadRequestError) as excinfo:
            convert_to_gemini_tool_call_result(message, None, custom_llm_provider=custom_llm_provider)

    assert signature not in str(excinfo.value)
    assert signature not in "".join(traceback.format_exception(excinfo.value))


@pytest.mark.parametrize(
    ("part_type", "drop_params"),
    [pytest.param("video_url", True, id="video-under-drop-params"), pytest.param("image_url", False, id="image")],
)
def test_dropped_tool_result_media_keeps_its_signed_link_out_of_the_logs(
    part_type: str, drop_params: bool, caplog: pytest.LogCaptureFixture
) -> None:
    signature: Final = uuid.uuid4().hex
    signed_url: Final = f"https://8.8.8.8/{uuid.uuid4()}.mp4?X-Goog-Signature={signature}"
    message: Final = _tool_result_with({"type": part_type, part_type: {"url": signed_url}})

    with respx.mock as router, caplog.at_level(logging.WARNING, logger="LiteLLM"):
        router.get(signed_url).respond(404)
        dropped: Final = convert_to_gemini_tool_call_result(
            message, None, custom_llm_provider="gemini", drop_params=drop_params
        )

    assert dropped == {"function_response": {"name": "find_clip", "response": {"ok": True}}}
    assert caplog.records
    assert signature not in caplog.text


_MP4_BYTES: Final = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
_HEIC_BYTES: Final = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic"
_XAVC_BYTES: Final = b"\x00\x00\x00\x18ftypXAVC\x00\x00\x00\x00XAVCmp42"
_QUICKTIME_BYTES: Final = b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00qt  "


@pytest.mark.parametrize(
    ("part_type", "suffix", "body", "mime_type"),
    [
        pytest.param("video_url", ".mp4", _MP4_BYTES, "video/mp4", id="mp4-link"),
        pytest.param("video_url", "", _MP4_BYTES, "video/mp4", id="mp4-bytes"),
        pytest.param("video_url", "", _XAVC_BYTES, "video/mp4", id="xavc-bytes"),
        pytest.param("video_url", "", _QUICKTIME_BYTES, "video/mov", id="quicktime-bytes"),
        pytest.param("image_url", "", _HEIC_BYTES, "image/heic", id="heic-bytes"),
    ],
)
def test_gemini_tool_result_media_served_as_octet_stream_keeps_its_real_type(
    part_type: str, suffix: str, body: bytes, mime_type: str
) -> None:
    media_url: Final = f"https://8.8.8.8/{uuid.uuid4()}{suffix}"
    message: Final = _tool_result_with({"type": part_type, part_type: {"url": media_url}})

    with respx.mock as router:
        router.get(media_url).respond(200, content=body, headers={"content-type": "application/octet-stream"})
        delivered: Final = convert_to_gemini_tool_call_result(message, None, custom_llm_provider="gemini")

    assert delivered == [
        {
            "function_response": {
                "name": "find_clip",
                "response": {"ok": True},
                "parts": [{"inline_data": {"data": base64.b64encode(body).decode(), "mime_type": mime_type}}],
            }
        }
    ]


_YOUTUBE_LINK: Final = "https://www.youtube.com/watch?v=aqz-KE-bpKQ"
_YOUTUBE_TOOL_RESULT: Final = {
    "role": "tool",
    "name": "find_clip",
    "content": [
        {"type": "text", "text": '{"ok":true}'},
        {"type": "video_url", "video_url": {"url": _YOUTUBE_LINK}},
    ],
}


def test_gemini_tool_result_youtube_video_reaches_vertex_by_reference() -> None:
    with respx.mock:
        delivered: Final = convert_to_gemini_tool_call_result(
            _YOUTUBE_TOOL_RESULT, None, custom_llm_provider="vertex_ai"
        )

    assert delivered == [
        {
            "function_response": {
                "name": "find_clip",
                "response": {"ok": True},
                "parts": [{"file_data": {"mime_type": "video/mp4", "file_uri": _YOUTUBE_LINK}}],
            }
        }
    ]


def test_gemini_tool_result_youtube_video_on_ai_studio_is_a_bad_request_instead_of_a_page_download() -> None:
    with respx.mock, pytest.raises(litellm.BadRequestError, match="require inline media data"):
        convert_to_gemini_tool_call_result(_YOUTUBE_TOOL_RESULT, None, custom_llm_provider="gemini")


@pytest.mark.parametrize(
    "part",
    [
        pytest.param({"type": "video_url", "video_url": {"url": _YOUTUBE_LINK}}, id="video_url"),
        pytest.param({"type": "file", "file": {"file_id": _YOUTUBE_LINK}}, id="file"),
    ],
)
def test_drop_params_drops_a_youtube_link_from_an_ai_studio_tool_result(part: dict[str, object]) -> None:
    with respx.mock:
        delivered: Final = convert_to_gemini_tool_call_result(
            _tool_result_with(part), None, custom_llm_provider="gemini", drop_params=True
        )

    assert delivered == {"function_response": {"name": "find_clip", "response": {"ok": True}}}


_CLIP_WITH_SETTINGS_RESULT: Final = {
    "role": "tool",
    "name": "find_clip",
    "content": [
        {"type": "text", "text": '{"ok":true}'},
        {
            "type": "video_url",
            "video_url": {
                "url": "data:video/mp4;base64,AAAAGGZ0eXA=",
                "detail": "high",
                "video_metadata": {"fps": 2, "content_layers": ["FRAMES"]},
            },
        },
    ],
}
_CLIP_WITH_CONTENT_LAYERS_RESULT: Final = _tool_result_with(
    {
        "type": "video_url",
        "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"content_layers": ["AUDIO"]}},
    }
)


def test_gemini_tool_result_video_carries_its_detail_and_metadata_into_the_function_response() -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        _CLIP_WITH_SETTINGS_RESULT, None, custom_llm_provider="gemini", model="gemini-3.8-flash"
    )

    assert delivered == [
        {
            "function_response": {
                "name": "find_clip",
                "response": {"ok": True},
                "parts": [
                    {
                        "inline_data": {"data": "AAAAGGZ0eXA=", "mime_type": "video/mp4"},
                        "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"},
                        "video_metadata": {"fps": 2, "contentLayers": ["FRAMES"]},
                    }
                ],
            }
        }
    ]


_INLINE_CLIP: Final = {"inline_data": {"data": "AAAAGGZ0eXA=", "mime_type": "video/mp4"}}
_INLINE_SOUND: Final = {"inline_data": {"data": "c291bmQ=", "mime_type": "audio/mpeg"}}
_INLINE_PDF: Final = {"inline_data": {"data": "JVBERg==", "mime_type": "application/pdf"}}
_SHEET_MIME: Final = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_SOUND_SLICE: Final = {"start_offset": "60s", "end_offset": "90s"}
_VERTEX_IGNORED_SETTINGS: Final = pytest.mark.parametrize(
    ("result", "ignored", "kept"),
    [
        pytest.param(
            _CLIP_WITH_SETTINGS_RESULT,
            "detail, video_metadata, video_metadata.content_layers",
            _INLINE_CLIP,
            id="video-detail-and-metadata",
        ),
        pytest.param(
            _CLIP_WITH_CONTENT_LAYERS_RESULT, "video_metadata.content_layers", _INLINE_CLIP, id="video-content-layers"
        ),
        pytest.param(
            _tool_result_with(
                {
                    "type": "file",
                    "file": {"file_data": "data:audio/mpeg;base64,c291bmQ=", "audio_metadata": _SOUND_SLICE},
                }
            ),
            "audio_metadata",
            _INLINE_SOUND,
            id="file-audio-slice",
        ),
        pytest.param(
            _tool_result_with(
                {
                    "type": "input_audio",
                    "input_audio": {"data": "c291bmQ=", "format": "mpeg", "audio_metadata": _SOUND_SLICE},
                }
            ),
            "audio_metadata",
            _INLINE_SOUND,
            id="input-audio-slice",
        ),
        pytest.param(
            _tool_result_with(
                {
                    "type": "file",
                    "file": {
                        "file_data": "data:application/pdf;base64,JVBERg==",
                        "detail": "high",
                        "document_metadata": {"start_page": 2},
                    },
                }
            ),
            "document_metadata",
            _INLINE_PDF,
            id="document-pages-beside-detail",
        ),
        pytest.param(
            _tool_result_with(
                {
                    "type": "file",
                    "file": {
                        "file_data": f"data:{_SHEET_MIME};base64,UEsDBA==",
                        "spreadsheet_metadata": {"sheet_index": 2},
                    },
                }
            ),
            "spreadsheet_metadata",
            {"inline_data": {"data": "UEsDBA==", "mime_type": _SHEET_MIME}},
            id="spreadsheet-sheet",
        ),
    ],
)


@_VERTEX_IGNORED_SETTINGS
def test_vertex_tool_result_media_settings_are_a_bad_request_since_vertex_ignores_them(
    result: ChatCompletionToolMessage, ignored: str, kept: dict[str, object]
) -> None:
    message: Final = f"Vertex ignores {ignored} on media inside a tool result"
    with pytest.raises(litellm.BadRequestError, match=message) as excinfo:
        convert_to_gemini_tool_call_result(result, None, custom_llm_provider="vertex_ai", model="gemini-3.8-flash")

    assert (excinfo.value.llm_provider, excinfo.value.model) == ("vertex_ai", "gemini-3.8-flash")


_MOVE_TO_USER_MESSAGE: Final = "Move the media to a user message, use a gemini/ model"


@pytest.mark.parametrize(
    ("media", "fixes"),
    [
        pytest.param(
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "detail": "high"}},
            _MOVE_TO_USER_MESSAGE,
            id="video-detail",
        ),
        pytest.param(
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"start_offset": "5s"}},
            },
            _MOVE_TO_USER_MESSAGE,
            id="video-offsets",
        ),
        pytest.param(
            {
                "type": "video_url",
                "video_url": {
                    "url": "data:video/mp4;base64,AAAAGGZ0eXA=",
                    "video_metadata": {"start_offset": "5s", "content_layers": ["AUDIO"]},
                },
            },
            "Use a gemini/ model",
            id="video-content-layers",
        ),
        pytest.param(
            {"type": "file", "file": {"file_data": "data:audio/mpeg;base64,c291bmQ=", "audio_metadata": _SOUND_SLICE}},
            "Use a gemini/ model",
            id="audio-slice",
        ),
    ],
)
def test_vertex_tool_result_refusal_suggests_a_user_message_only_when_vertex_honors_the_settings_there(
    media: dict[str, object], fixes: str
) -> None:
    with pytest.raises(litellm.BadRequestError, match=re.escape(f"inside a tool result. {fixes}, remove them")):
        convert_to_gemini_tool_call_result(
            _tool_result_with(media), None, custom_llm_provider="vertex_ai", model="gemini-3.8-flash"
        )


@pytest.mark.parametrize(
    ("media", "kept"),
    [
        pytest.param(
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "detail": "auto"}},
            _INLINE_CLIP,
            id="detail-auto",
        ),
        pytest.param(
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"label": "x"}},
            },
            _INLINE_CLIP,
            id="no-op-metadata",
        ),
        pytest.param(
            {"type": "file", "file": {"file_data": "data:application/pdf;base64,JVBERg==", "detail": "high"}},
            _INLINE_PDF,
            id="detail-on-a-document",
        ),
        pytest.param(
            {
                "type": "file",
                "file": {"file_data": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"start_offset": "5s"}},
            },
            _INLINE_CLIP,
            id="offsets-on-a-video-file",
        ),
        pytest.param(
            {
                "type": "image_url",
                "image_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"start_offset": "5s"}},
            },
            _INLINE_CLIP,
            id="offsets-on-a-video-image-url",
        ),
        pytest.param(
            {
                "type": "video_url",
                "video_url": {"url": "data:video/mp4;base64,AAAAGGZ0eXA=", "video_metadata": {"content_layers": []}},
            },
            _INLINE_CLIP,
            id="empty-content-layers",
        ),
    ],
)
def test_vertex_tool_result_media_settings_that_change_nothing_are_sent_without_error(
    media: dict[str, object], kept: dict[str, object]
) -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        _tool_result_with(media), None, custom_llm_provider="vertex_ai", model="gemini-3.8-flash"
    )

    assert delivered == [{"function_response": {"name": "find_clip", "response": {"ok": True}, "parts": [kept]}}]


@_VERTEX_IGNORED_SETTINGS
def test_drop_params_sends_vertex_tool_result_media_without_its_settings(
    result: ChatCompletionToolMessage, ignored: str, kept: dict[str, object]
) -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        result, None, custom_llm_provider="vertex_ai", model="gemini-3.8-flash", drop_params=True
    )

    assert delivered == [{"function_response": {"name": "find_clip", "response": {"ok": True}, "parts": [kept]}}]


_CLIP_WITH_SLICE_AND_LAYERS: Final = {
    "type": "video_url",
    "video_url": {
        "url": "data:video/mp4;base64,AAAAGGZ0eXA=",
        "video_metadata": {"start_offset": "5s", "end_offset": "30s", "content_layers": ["AUDIO"]},
    },
}


def test_vertex_tool_result_media_sent_beside_the_function_response_is_refused_like_user_media() -> None:
    with pytest.raises(
        litellm.BadRequestError,
        match=re.escape("Vertex ignores video_metadata.content_layers on media. Use a gemini/ model"),
    ):
        convert_to_gemini_tool_call_result(
            _tool_result_with(_CLIP_WITH_SLICE_AND_LAYERS),
            None,
            custom_llm_provider="vertex_ai",
            model="gemini-3.8-flash",
            supports_multimodal_function_responses=False,
        )


def test_drop_params_keeps_the_offsets_vertex_honors_on_tool_result_media_beside_the_function_response() -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        _tool_result_with(_CLIP_WITH_SLICE_AND_LAYERS),
        None,
        custom_llm_provider="vertex_ai",
        model="gemini-3.8-flash",
        supports_multimodal_function_responses=False,
        drop_params=True,
    )

    assert delivered == [
        {"function_response": {"name": "find_clip", "response": {"ok": True}}},
        {**_INLINE_CLIP, "video_metadata": {"startOffset": "5s", "endOffset": "30s"}},
    ]


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_gemini_tool_result_image_carries_its_detail_into_the_function_response(custom_llm_provider: str) -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        {
            "role": "tool",
            "name": "find_clip",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "low"}}
            ],
        },
        None,
        custom_llm_provider=custom_llm_provider,
        model="gemini-3.8-flash",
    )

    assert delivered[0]["function_response"]["parts"] == [
        {
            "inline_data": {"data": "iVBORw0KGgo=", "mime_type": "image/png"},
            "media_resolution": {"level": "MEDIA_RESOLUTION_LOW"},
        }
    ]


@pytest.mark.parametrize("custom_llm_provider", ["gemini", "vertex_ai"])
def test_gemini_tool_result_video_url_linking_a_web_page_is_a_bad_request_instead_of_sending_html(
    monkeypatch: pytest.MonkeyPatch, custom_llm_provider: str
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    page_url: Final = f"https://videos.example/watch/{uuid.uuid4()}"
    page_result: Final = {
        "role": "tool",
        "name": "find_clip",
        "content": [{"type": "text", "text": '{"ok":true}'}, {"type": "video_url", "video_url": {"url": page_url}}],
    }

    with respx.mock:
        respx.get(page_url).mock(
            return_value=httpx.Response(200, text="<html>clip</html>", headers={"content-type": "text/html"})
        )
        with pytest.raises(litellm.BadRequestError, match="but it holds text/html") as excinfo:
            convert_to_gemini_tool_call_result(page_result, None, custom_llm_provider=custom_llm_provider)
        dropped: Final = convert_to_gemini_tool_call_result(
            page_result, None, custom_llm_provider=custom_llm_provider, drop_params=True
        )

    assert excinfo.value.llm_provider == custom_llm_provider
    assert dropped == {"function_response": {"name": "find_clip", "response": {"ok": True}}}


def test_gemini_tool_result_video_keeps_its_settings_beside_the_function_response() -> None:
    delivered: Final = convert_to_gemini_tool_call_result(
        _CLIP_WITH_SETTINGS_RESULT,
        None,
        supports_multimodal_function_responses=False,
        custom_llm_provider="gemini",
        model="gemini-3.8-flash",
    )

    assert delivered == [
        {"function_response": {"name": "find_clip", "response": {"ok": True}}},
        {
            "inline_data": {"data": "AAAAGGZ0eXA=", "mime_type": "video/mp4"},
            "media_resolution": {"level": "MEDIA_RESOLUTION_HIGH"},
            "video_metadata": {"fps": 2, "contentLayers": ["FRAMES"]},
        },
    ]


def test_convert_gemini_tool_call_result_with_anthropic_image_block():
    """
    Test that Anthropic-native image blocks in tool_result list content are
    converted to Gemini inline_data instead of being silently dropped.
    Fixes: https://github.com/BerriAI/litellm/issues/23712
    """
    tiny_png_b64 = base64.b64encode(b"PNG_PLACEHOLDER").decode()

    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_123",
        content=[
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": tiny_png_b64,
                },
            }
        ],
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_123",
                "type": "function",
                "index": 0,
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ],
    }

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result)
    assert len(inline_parts) == 1, "expected exactly one inline_data part"
    assert inline_parts[0]["mime_type"] == "image/png"
    assert inline_parts[0]["data"] == tiny_png_b64


def test_convert_gemini_tool_call_result_with_multiple_anthropic_image_blocks():
    """
    Test that multiple Anthropic-native image blocks in a single tool_result
    are all preserved as separate inline_data parts instead of only the last
    one being kept.
    Fixes: https://github.com/BerriAI/litellm/issues/23712
    """
    png_b64 = base64.b64encode(b"PNG_PLACEHOLDER").decode()
    jpeg_b64 = base64.b64encode(b"JPEG_PLACEHOLDER").decode()

    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_multi",
        content=[
            {"type": "text", "text": "here are two images"},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": png_b64,
                },
            },
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": jpeg_b64,
                },
            },
        ],
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_multi",
                "type": "function",
                "index": 0,
                "function": {"name": "screenshot", "arguments": "{}"},
            }
        ],
    }

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result)
    assert len(inline_parts) == 2, f"expected 2 inline_data parts, got {len(inline_parts)}"
    mime_types = {p["mime_type"] for p in inline_parts}
    assert mime_types == {"image/png", "image/jpeg"}


def test_convert_gemini_tool_call_result_with_data_url_string():
    """
    Test that a data-URL string in tool_result content is converted to
    Gemini inline_data instead of being passed as plain text.
    Fixes: https://github.com/BerriAI/litellm/issues/23712
    """
    tiny_png_b64 = base64.b64encode(b"PNG_PLACEHOLDER").decode()

    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_456",
        content=f"data:image/png;base64,{tiny_png_b64}",
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_456",
                "type": "function",
                "index": 0,
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ],
    }

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result)
    assert len(inline_parts) == 1, "data-URL image string was not converted to inline_data"
    assert inline_parts[0]["mime_type"] == "image/png"
    assert inline_parts[0]["data"] == tiny_png_b64


def test_convert_gemini_tool_call_result_with_data_url_extra_params():
    """
    Test that a data-URL with extra MIME parameters (e.g. charset) produces
    a clean mime_type without the extra parameters.
    """
    tiny_png_b64 = base64.b64encode(b"PNG_PLACEHOLDER").decode()

    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_extra",
        content=f"data:image/png;charset=UTF-8;base64,{tiny_png_b64}",
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_extra",
                "type": "function",
                "index": 0,
                "function": {"name": "read_file", "arguments": "{}"},
            }
        ],
    }

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )
    inline_parts = _get_gemini_function_response_inline_data_parts(result)
    assert len(inline_parts) == 1
    assert inline_parts[0]["mime_type"] == "image/png", (
        f"expected clean 'image/png', got '{inline_parts[0]['mime_type']}'"
    )


def _gemini_tool_result_fixture(
    content: str,
) -> tuple[ChatCompletionToolMessage, dict]:
    message = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_schema",
        content=content,
    )
    last_message_with_tool_calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_schema",
                "type": "function",
                "index": 0,
                "function": {"name": "inspect_schema", "arguments": "{}"},
            }
        ],
    }
    return message, last_message_with_tool_calls


def test_convert_gemini_tool_result_wraps_output_containing_json_schema_ref():
    """
    Gemini treats {"$ref": ...} objects inside function_response.response as
    references to named parts in function_response.parts, so schema-bearing
    tool output must be delivered opaquely instead of structurally.
    Fixes: https://github.com/BerriAI/litellm/issues/38223
    """
    schema_json = (
        '{"$defs":{"humanScalar":{"type":"string"}},'
        '"type":"object","properties":{"value":{"$ref":"#/$defs/humanScalar"}}}'
    )
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(schema_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    function_response = result["function_response"]
    assert function_response["name"] == "inspect_schema"
    assert function_response["response"] == {"content": schema_json}


def test_convert_gemini_tool_result_wraps_deeply_nested_json_schema_ref():
    """
    A $ref key at any depth must trigger opaque delivery.
    Fixes: https://github.com/BerriAI/litellm/issues/38223
    """
    nested_json = '{"results":[{"schemas":[{"node":{"$ref":"#/$defs/deep"}}]}]}'
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(nested_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    function_response = result["function_response"]
    assert function_response["response"] == {"content": nested_json}


def test_convert_gemini_tool_result_wraps_non_schema_string_ref():
    """Gemini reads any non-empty string $ref as a part name, a MongoDB DBRef included."""
    dbref_json = '{"owner":{"$ref":"users","$id":{"$oid":"64b7f0c2a1"}}}'
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(dbref_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    assert result["function_response"]["response"] == {"content": dbref_json}


def test_convert_gemini_tool_result_wraps_top_level_ref():
    """A $ref on the tool result's root object is read as a part name too."""
    root_ref_json = '{"$ref":"#/$defs/Config","$defs":{"Config":{"type":"object"}}}'
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(root_ref_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    assert result["function_response"]["response"] == {"content": root_ref_json}


def _json_unicode_escape(text: str) -> str:
    return "".join(f"\\u{ord(char):04x}" for char in text)


@pytest.mark.parametrize(
    "ref_key",
    ["$ref"[:index] + _json_unicode_escape("$ref"[index]) + "$ref"[index + 1 :] for index in range(4)],
)
def test_convert_gemini_tool_result_wraps_unicode_escaped_ref_key(ref_key: str):
    """A $ref key spelled with JSON unicode escapes still decodes to $ref, so it must be wrapped too."""
    escaped_json = '{"v":{"' + ref_key + '":"#/a"}}'
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(escaped_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    assert result["function_response"]["response"] == {"content": escaped_json}


@pytest.mark.parametrize(
    "schema_json",
    [
        '{"$defs":{"Foo":{"type":"string"}},"type":"object","properties":{"bar":{"type":"string"}}}',
        '{"definitions":{"Foo":{"type":"string"}},"type":"object","properties":{"bar":{"type":"string"}}}',
        '{"status":"ok","count":2,"tags":["a","b"]}',
        '{"v":{"$ref":null}}',
        '{"v":{"$ref":""}}',
        '{"v":{"$ref":5}}',
        '{"v":{"$ref":true}}',
        '{"v":{"$ref":{"a":1}}}',
        '{"v":{"$ref":["#/a"]}}',
        '{"columns":["user","name"],"rows":[[{"$ref":"#/users/1"},"alice"]]}',
        '{"a":[1,[{"b":{"$ref":"x"}}]]}',
    ],
)
def test_convert_gemini_tool_result_preserves_structured_passthrough_without_part_references(
    schema_json: str,
):
    """
    Gemini only rejects a $ref holding a non-empty string outside a list nested
    directly in a list, so tool output with no $ref, a $ref holding any other
    value, or a $ref under a list of lists stays structured.
    Google does not document that rule. It was observed on the Gemini API and
    Vertex AI (gemini-3.8-flash, gemini-4-argon) on 2026-10-15.
    Fixes: https://github.com/BerriAI/litellm/issues/38223
    """
    message, last_message_with_tool_calls = _gemini_tool_result_fixture(schema_json)

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    function_response = result["function_response"]
    assert function_response["name"] == "inspect_schema"
    assert function_response["response"] == json.loads(schema_json)


def test_convert_gemini_tool_result_malformed_json_still_wrapped_as_content():
    """Unparseable tool output keeps taking the existing content-wrapping path."""
    message, last_message_with_tool_calls = _gemini_tool_result_fixture("{not valid json")

    result = convert_to_gemini_tool_call_result(
        message=message,
        last_message_with_tool_calls=last_message_with_tool_calls,
    )

    assert result["function_response"]["response"] == {"content": "{not valid json"}


def test_bedrock_tools_unpack_defs():
    """
    Test that the unpack_defs method handles nested $ref inside anyOf items correctly
    """
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    circularRefSchema = {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": ["doc"]},
            "content": {"type": "array", "items": {"$ref": "#/$defs/node"}},
        },
        "required": ["type", "content"],
        "additionalProperties": False,
        "$defs": {
            "node": {
                "type": "object",
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["bulletList"]},
                            "content": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/listItem"},
                            },
                        },
                        "required": ["type"],
                        "additionalProperties": True,
                    },
                    {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string", "enum": ["orderedList"]},
                            "content": {
                                "type": "array",
                                "items": {"$ref": "#/$defs/listItem"},
                            },
                        },
                        "required": ["type"],
                        "additionalProperties": True,
                    },
                ],
            },
            "listItem": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "enum": ["listItem"]},
                    "content": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                },
                "required": ["type"],
                "additionalProperties": True,
            },
        },
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "json_schema",
                "description": "Process the content using json schema validation",
                "parameters": circularRefSchema,
            },
        }
    ]

    _bedrock_tools_pt(tools=tools)


@pytest.mark.parametrize(
    "parameters",
    [
        {"type": ["object", "null"]},
        {"type": "object", "properties": {"tier": {"type": "integer"}}, "$defs": [{"type": "string"}]},
    ],
    ids=["root_type_list", "defs_list"],
)
def test_bedrock_tools_pt_sends_malformed_parameters_as_an_object_schema(parameters: dict[str, object]) -> None:
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    tools: Final = [{"type": "function", "function": {"name": "json_tool_call", "parameters": parameters}}]

    input_schema: Final = _bedrock_tools_pt(tools=tools)[0]["toolSpec"]["inputSchema"]["json"]

    assert input_schema["type"] == "object"
    assert "$defs" not in input_schema


_ADDRESS_SCHEMA: Final = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}


@pytest.mark.parametrize(
    ("legacy_defs", "ref"),
    [
        ({"definitions": {"Address": _ADDRESS_SCHEMA}}, "#/definitions/Address"),
        ({"components": {"schemas": {"Address": _ADDRESS_SCHEMA}}}, "#/components/schemas/Address"),
    ],
    ids=["definitions", "components_schemas"],
)
def test_bedrock_tools_pt_inlines_legacy_definitions_for_claude(legacy_defs: dict[str, object], ref: str) -> None:
    parameters: Final = {"type": "object", "properties": {"home": {"$ref": ref}}, "required": ["home"], **legacy_defs}
    tools: Final = [{"type": "function", "function": {"name": "save_address", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"home": _ADDRESS_SCHEMA}, "required": ["home"]}


@pytest.mark.parametrize(
    "legacy_defs",
    [{"definitions": 5}, {"components": "openapi", "definitions": {"Address": _ADDRESS_SCHEMA}}],
    ids=["definitions_not_a_map", "components_not_a_map"],
)
def test_bedrock_tools_pt_drops_a_malformed_legacy_defs_block_for_claude(legacy_defs: dict[str, object]) -> None:
    parameters: Final = {"type": "object", "properties": {"name": {"type": "string"}}, **legacy_defs}
    tools: Final = [{"type": "function", "function": {"name": "save_name", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"name": {"type": "string"}}, "required": []}


def test_bedrock_tools_pt_sends_strict_claude_tools_with_their_defs() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {"home": {"$ref": "#/$defs/Address"}},
        "required": ["home"],
        "additionalProperties": False,
        "$defs": {"Address": {**_ADDRESS_SCHEMA, "additionalProperties": False}},
    }
    tools: Final = [
        {"type": "function", "function": {"name": "save_address", "strict": True, "parameters": parameters}}
    ]

    tool_spec: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-haiku-4-5-20251001-v1:0")[0]["toolSpec"]

    assert tool_spec["strict"] is True
    assert tool_spec["inputSchema"]["json"] == parameters


def test_bedrock_tools_pt_resolves_a_root_ref_for_claude_and_keeps_its_defs() -> None:
    node: Final = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
        "required": ["name", "children"],
    }
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "save_tree", "parameters": {"$defs": {"Node": node}, "$ref": "#/$defs/Node"}},
        }
    ]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {**node, "$defs": {"Node": node}}


def test_bedrock_tools_pt_follows_a_chain_of_root_refs_for_claude() -> None:
    defs: Final = {"Alias": {"$ref": "#/$defs/Address"}, "Address": _ADDRESS_SCHEMA}
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "save_address", "parameters": {"$ref": "#/$defs/Alias", "$defs": defs}},
        }
    ]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == _ADDRESS_SCHEMA


@pytest.mark.parametrize("hops", [32, 40])
def test_bedrock_tools_pt_keeps_the_arguments_of_a_root_ref_chain_past_the_hop_limit_for_claude(hops: int) -> None:
    aliases: Final = {f"Alias{i}": {"$ref": f"#/$defs/Alias{i + 1}"} for i in range(hops)}
    defs: Final = {**aliases, f"Alias{hops}": _ADDRESS_SCHEMA}
    tools: Final = [
        {
            "type": "function",
            "function": {"name": "save_address", "parameters": {"$ref": "#/$defs/Alias0", "$defs": defs}},
        }
    ]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["properties"] == _ADDRESS_SCHEMA["properties"]
    assert sent["required"] == _ADDRESS_SCHEMA["required"]


_ORDER_SCHEMA: Final = {
    "type": "object",
    "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
    "required": ["street", "city"],
}


@pytest.mark.parametrize(
    ("siblings", "expected"),
    [
        (
            {"type": "object", "properties": {}, "additionalProperties": False},
            {**_ORDER_SCHEMA, "additionalProperties": False},
        ),
        (
            {
                "properties": {"city": {"type": "string", "enum": ["Paris"]}, "note": {"type": "string"}},
                "required": ["note"],
            },
            {
                "type": "object",
                "properties": {
                    "street": {"type": "string"},
                    "city": {"type": "string", "enum": ["Paris"]},
                    "note": {"type": "string"},
                },
                "required": ["street", "city", "note"],
            },
        ),
    ],
    ids=["mcp_normalized_empty_properties", "root_properties_win"],
)
def test_bedrock_tools_pt_merges_root_ref_siblings_into_its_target_for_claude(
    siblings: dict[str, object], expected: dict[str, object]
) -> None:
    parameters: Final = {"$ref": "#/$defs/Order", "$defs": {"Order": _ORDER_SCHEMA}, **siblings}
    tools: Final = [{"type": "function", "function": {"name": "ship_order", "strict": True, "parameters": parameters}}]

    tool_spec: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-haiku-4-5-20251001-v1:0")[0]["toolSpec"]

    assert tool_spec["inputSchema"]["json"] == expected


def test_bedrock_tools_pt_sends_claude_only_the_defs_its_refs_reach() -> None:
    defs: Final = {
        "Home": {"type": "object", "properties": {"address": {"$ref": "#/$defs/Address"}}},
        "Address": _ADDRESS_SCHEMA,
        "Place": _ORDER_SCHEMA,
        "Unused": {"type": "string"},
    }
    properties: Final = {
        "home": {"$ref": "#/$defs/Home"},
        "city": {"$ref": "#/$defs/Place/properties/city"},
        "same_home": {"$ref": "#/properties/home"},
        "parent": {"$ref": "#"},
    }
    parameters: Final = {"type": "object", "properties": properties, "$defs": defs}
    tools: Final = [{"type": "function", "function": {"name": "save_home", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["$defs"] == {"Home": defs["Home"], "Address": _ADDRESS_SCHEMA, "Place": _ORDER_SCHEMA}


def test_bedrock_tools_pt_keeps_a_claude_def_whose_name_its_ref_escapes() -> None:
    defs: Final = {"a/b c~1": _ADDRESS_SCHEMA, "Unused": {"type": "string"}}
    parameters: Final = {"type": "object", "properties": {"home": {"$ref": "#/$defs/a~1b%20c~01"}}, "$defs": defs}
    tools: Final = [{"type": "function", "function": {"name": "save_home", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["$defs"] == {"a/b c~1": _ADDRESS_SCHEMA}


@pytest.mark.parametrize(
    "home",
    [{"$ref": "#home"}, {"$dynamicRef": "#home"}, {"$ref": "#/$defs"}],
    ids=["anchor_ref", "dynamic_ref", "whole_defs_ref"],
)
def test_bedrock_tools_pt_keeps_every_claude_def_when_a_ref_may_reach_one_by_other_means(
    home: dict[str, object],
) -> None:
    defs: Final = {"Home": {"$anchor": "home", **_ADDRESS_SCHEMA}, "Spare": {"type": "string"}}
    parameters: Final = {"type": "object", "properties": {"home": home}, "$defs": defs}
    tools: Final = [{"type": "function", "function": {"name": "save_home", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["$defs"] == defs


def _with_root_defs_inlined(schema: object, defs: Mapping[str, object]) -> object:
    if isinstance(schema, list):
        return [_with_root_defs_inlined(item, defs) for item in schema]
    if not isinstance(schema, dict):
        return schema
    ref: Final = schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        return _with_root_defs_inlined(defs[ref.removeprefix("#/$defs/")], defs)
    return {key: _with_root_defs_inlined(value, defs) for key, value in schema.items()}


_SHIP_TO: Final = {"type": "object", "properties": {"to": {"$ref": "#/$defs/Address"}}, "required": ["to"]}
_ZIP_ONLY: Final = {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}


@pytest.mark.parametrize(
    "parameters",
    [
        {"$ref": "#/definitions/Ship", "definitions": {"Ship": _SHIP_TO}, "$defs": {"Address": _ADDRESS_SCHEMA}},
        {"$ref": "#/$defs/Ship", "$defs": {"Ship": {**_SHIP_TO, "$defs": {"Address": _ADDRESS_SCHEMA}}}},
        {
            "type": "object",
            "properties": {"to": {"$ref": "#/%24defs/Address"}},
            "required": ["to"],
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
        {
            "type": "object",
            "properties": {"to": {"$ref": "#/definitions/Address"}},
            "required": ["to"],
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
        {
            "type": "object",
            "properties": {"ship": {"$ref": "#/definitions/Ship"}},
            "required": ["ship"],
            "definitions": {"Ship": _SHIP_TO},
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
        {
            "type": "object",
            "properties": {"ship": {**_SHIP_TO, "$defs": {"Address": _ADDRESS_SCHEMA}}},
            "required": ["ship"],
            "$defs": {"Unused": {"type": "string"}},
        },
        {
            "type": "object",
            "properties": {
                "ship": {
                    "type": "object",
                    "properties": {"gift": {"type": "boolean"}},
                    "dependencies": {"gift": {"properties": {"to": {"$ref": "#/$defs/Address"}}}},
                }
            },
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
        {
            "type": "object",
            "properties": {"ship": {**_SHIP_TO, "$defs": {"Address": _ZIP_ONLY}}},
            "required": ["ship"],
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
        {
            "type": "object",
            "properties": {"ship": {"$ref": "#/$defs/Ship"}},
            "required": ["ship"],
            "$defs": {"Ship": {**_SHIP_TO, "$defs": {"Address": _ZIP_ONLY}}, "Address": _ADDRESS_SCHEMA},
        },
        {"$ref": "/$defs/Ship", "$defs": {"Ship": _SHIP_TO, "Address": _ADDRESS_SCHEMA}},
        {
            "type": "object",
            "properties": {"to": {"$ref": "/$defs/Address"}},
            "required": ["to"],
            "$defs": {"Address": _ADDRESS_SCHEMA},
        },
    ],
    ids=[
        "root_ref_into_definitions_beside_defs",
        "root_ref_target_with_its_own_defs",
        "percent_encoded_defs_pointer",
        "definitions_pointer_into_root_defs",
        "property_ref_into_definitions_that_refs_defs",
        "property_with_its_own_defs",
        "ref_under_dependencies",
        "property_defs_shadowing_a_root_name",
        "defs_entry_shadowing_a_root_name",
        "root_ref_without_a_leading_hash",
        "property_ref_without_a_leading_hash",
    ],
)
def test_bedrock_tools_pt_sends_claude_a_schema_that_means_what_full_inlining_does(
    parameters: dict[str, object],
) -> None:
    tools: Final = [{"type": "function", "function": {"name": "ship", "parameters": parameters}}]

    claude: Final = _bedrock_tools_pt(deepcopy(tools), model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]
    inlined: Final = _bedrock_tools_pt(deepcopy(tools), model="us.amazon.nova-2-lite-v1:0")[0]["toolSpec"]

    claude_schema: Final = claude["inputSchema"]["json"]
    claude_body: Final = {key: value for key, value in claude_schema.items() if key != "$defs"}
    assert _with_root_defs_inlined(claude_body, claude_schema.get("$defs", {})) == inlined["inputSchema"]["json"]


def test_bedrock_tools_pt_spends_no_inlining_budget_on_unused_claude_defs() -> None:
    big: Final = {"type": "string", "description": "x" * 1_000_000}
    unused: Final = {f"Unused{i}": {"$ref": "#/definitions/Big"} for i in range(11)}
    parameters: Final = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "$defs": unused,
        "definitions": {"Big": big},
    }
    tools: Final = [{"type": "function", "function": {"name": "t", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def test_bedrock_tools_pt_spends_no_inlining_budget_on_claude_defs_only_unused_definitions_reach() -> None:
    big: Final = {"type": "string", "description": "x" * 1_000_000}
    heavy: Final = {"type": "object", "properties": {f"p{i}": {"$ref": "#/definitions/Big"} for i in range(11)}}
    parameters: Final = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "$defs": {"Heavy": heavy},
        "definitions": {"Big": big, "Unused": {"$ref": "#/$defs/Heavy"}},
    }
    tools: Final = [{"type": "function", "function": {"name": "t", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


@pytest.mark.parametrize("model", ["us.anthropic.claude-sonnet-5-5", "us.amazon.nova-2-lite-v1:0"])
def test_bedrock_tools_pt_spends_no_inlining_budget_on_unused_legacy_definitions(model: str) -> None:
    big: Final = {"type": "string", "description": "x" * 1_000_000}
    unused: Final = {f"Unused{i}": {"$ref": "#/definitions/Big"} for i in range(11)}
    parameters: Final = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
        "definitions": {"Big": big, **unused},
    }
    tools: Final = [{"type": "function", "function": {"name": "t", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model=model)[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}


def test_bedrock_tools_pt_resolves_a_root_ref_targets_refs_to_its_own_defs_for_claude() -> None:
    zip_only: Final = {"type": "object", "properties": {"zip": {"type": "string"}}, "required": ["zip"]}
    request: Final = {
        "type": "object",
        "properties": {"to": {"$ref": "#/$defs/Address"}},
        "required": ["to"],
        "$defs": {"Address": zip_only},
    }
    parameters: Final = {"$ref": "#/$defs/Request", "$defs": {"Request": request, "Address": _ADDRESS_SCHEMA}}
    tools: Final = [{"type": "function", "function": {"name": "send", "parameters": parameters}}]

    sent_to_claude: Final = _bedrock_tools_pt(deepcopy(tools), model="us.anthropic.claude-sonnet-5-5")
    sent_to_nova: Final = _bedrock_tools_pt(deepcopy(tools), model="us.amazon.nova-2-lite-v1:0")

    assert sent_to_claude[0]["toolSpec"]["inputSchema"]["json"]["properties"] == {"to": zip_only}
    assert sent_to_claude == sent_to_nova


def test_bedrock_tools_pt_keeps_defs_a_root_ref_target_repeats_unchanged_for_claude() -> None:
    request: Final = {
        "type": "object",
        "properties": {"to": {"$ref": "#/$defs/Address"}},
        "required": ["to"],
        "$defs": {"Address": _ADDRESS_SCHEMA},
    }
    parameters: Final = {"$ref": "#/$defs/Request", "$defs": {"Request": request, "Address": _ADDRESS_SCHEMA}}
    tools: Final = [{"type": "function", "function": {"name": "send", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {
        "type": "object",
        "properties": {"to": {"$ref": "#/$defs/Address"}},
        "required": ["to"],
        "$defs": {"Address": _ADDRESS_SCHEMA},
    }


def test_bedrock_tools_pt_sends_claude_tools_whose_properties_have_non_string_keys() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {1: {"type": "string"}, "home": {"$ref": "#/$defs/Address"}},
        "$defs": {"Address": _ADDRESS_SCHEMA},
    }
    tools: Final = [{"type": "function", "function": {"name": "t", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["properties"] == {1: {"type": "string"}, "home": {"$ref": "#/$defs/Address"}}
    assert sent["$defs"] == {"Address": _ADDRESS_SCHEMA}


def test_bedrock_tools_pt_inlines_boolean_definitions_as_the_schemas_they_mean() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {"anything": {"$ref": "#/$defs/Anything"}, "nothing": {"$ref": "#/$defs/Nothing"}},
        "$defs": {"Anything": True, "Nothing": False},
    }
    tools: Final = [{"type": "function", "function": {"name": "t", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.amazon.nova-2-lite-v1:0")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["properties"] == {"anything": {}, "nothing": {"not": {}}}


def test_bedrock_tools_pt_keeps_defs_for_claude_behind_any_region_prefix() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {"to": {"$ref": "#/$defs/Address"}},
        "required": ["to"],
        "$defs": {"Address": _ADDRESS_SCHEMA},
    }
    tools: Final = [{"type": "function", "function": {"name": "ship", "parameters": deepcopy(parameters)}}]

    sent: Final = _bedrock_tools_pt(tools, model="ca.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == parameters


def test_bedrock_tools_pt_sends_no_defs_to_models_that_need_inlining() -> None:
    parameters: Final = {"$ref": "#/$defs/Ship", "$defs": {"Ship": {**_SHIP_TO, "$defs": {"Address": _ADDRESS_SCHEMA}}}}
    tools: Final = [{"type": "function", "function": {"name": "ship", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.amazon.nova-2-lite-v1:0")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"to": _ADDRESS_SCHEMA}, "required": ["to"]}


def test_bedrock_tools_pt_inlines_legacy_refs_under_a_root_defs_ref_for_claude() -> None:
    defs: Final = {
        "Home": {
            "type": "object",
            "properties": {"address": {"$ref": "#/definitions/Address"}},
            "required": ["address"],
        }
    }
    parameters: Final = {"$ref": "#/$defs/Home", "$defs": defs, "definitions": {"Address": _ADDRESS_SCHEMA}}
    tools: Final = [{"type": "function", "function": {"name": "save_home", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {"type": "object", "properties": {"address": _ADDRESS_SCHEMA}, "required": ["address"]}


def test_bedrock_tools_pt_inlines_only_legacy_refs_for_claude() -> None:
    parameters: Final = {
        "type": "object",
        "properties": {"home": {"$ref": "#/definitions/Address"}, "work": {"$ref": "#/$defs/Address"}},
        "required": ["home", "work"],
        "definitions": {"Address": _ADDRESS_SCHEMA},
        "$defs": {"Address": {"type": "string"}},
    }
    tools: Final = [{"type": "function", "function": {"name": "save_addresses", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent == {
        "type": "object",
        "properties": {"home": _ADDRESS_SCHEMA, "work": {"$ref": "#/$defs/Address"}},
        "required": ["home", "work"],
        "$defs": {"Address": {"type": "string"}},
    }


def test_bedrock_tools_pt_keeps_claude_defs_refs_beside_an_empty_definitions_block() -> None:
    depth: Final = 17
    branches: Final = {
        f"L{i}": {
            "type": "object",
            "properties": {"left": {"$ref": f"#/$defs/L{i + 1}"}, "right": {"$ref": f"#/$defs/L{i + 1}"}},
        }
        for i in range(depth)
    }
    defs: Final = {**branches, f"L{depth}": {"type": "string"}}
    parameters: Final = {
        "type": "object",
        "properties": {"root": {"$ref": "#/$defs/L0"}},
        "$defs": defs,
        "definitions": {},
    }
    tools: Final = [{"type": "function", "function": {"name": "tree", "parameters": parameters}}]

    sent: Final = _bedrock_tools_pt(tools, model="us.anthropic.claude-sonnet-5-5")[0]["toolSpec"]["inputSchema"]["json"]

    assert sent["properties"] == {"root": {"$ref": "#/$defs/L0"}}
    assert sent["$defs"] == defs


def test_bedrock_tools_pt_strict_parameter():
    """Regression for strict tools on the Bedrock Converse path.

    Claude on Bedrock honours strict in toolSpec (with additionalProperties, which
    Bedrock requires alongside strict); without forwarding it the model ignores the
    enum constraint the caller asked for. Every other Bedrock family (Nova, Llama,
    GPT-OSS) rejects the strict field, so it must only be forwarded for Claude.
    """
    tools_with_strict = [
        {
            "type": "function",
            "function": {
                "name": "generate_sql",
                "strict": True,
                "description": "Generate a SQL query",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                    "additionalProperties": False,
                },
            },
        }
    ]
    result = _bedrock_tools_pt(tools_with_strict, model="anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert result[0]["toolSpec"]["strict"] is True
    assert result[0]["toolSpec"]["inputSchema"]["json"]["additionalProperties"] is False

    result = _bedrock_tools_pt(tools_with_strict, model="us.amazon.nova-micro-v1:0")
    assert "strict" not in result[0]["toolSpec"]
    assert "additionalProperties" not in result[0]["toolSpec"]["inputSchema"]["json"]

    tools_without_strict = [
        {
            "type": "function",
            "function": {
                "name": "generate_sql",
                "description": "Generate a SQL query",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    result = _bedrock_tools_pt(tools_without_strict, model="anthropic.claude-sonnet-4-5-20250929-v1:0")
    assert "strict" not in result[0]["toolSpec"]
    assert "additionalProperties" not in result[0]["toolSpec"]["inputSchema"]["json"]


def test_bedrock_image_processor_content_type_fallback_url_extension():
    """
    Test that _post_call_image_processing falls back to URL extension
    when content-type is binary/octet-stream or application/octet-stream
    """
    import base64

    # Create mock response with binary/octet-stream content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    # Create a simple PNG header (magic bytes)
    png_header = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"
    png_content = png_header + b"\x00" * 100  # Add some padding
    mock_response.content = png_content

    # Test with .png URL
    image_url = "https://example.com/test-image.png"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert content_type == "image/png"
    assert base64_bytes == base64.b64encode(png_content).decode("utf-8")


def test_bedrock_image_processor_content_type_fallback_binary_detection():
    """
    Test that _post_call_image_processing falls back to binary content detection
    when content-type is missing and URL extension is not recognized
    """
    import base64

    # Create mock response with no content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = None

    # Create a JPEG header (magic bytes)
    jpeg_header = b"\xff\xd8\xff"
    jpeg_content = jpeg_header + b"\x00" * 100  # Add some padding
    mock_response.content = jpeg_content

    # Test with URL without extension
    image_url = "https://example.com/test-image-without-extension"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert content_type == "image/jpeg"
    assert base64_bytes == base64.b64encode(jpeg_content).decode("utf-8")


def test_bedrock_image_processor_content_type_fallback_application_octet_stream():
    """
    Test that _post_call_image_processing handles application/octet-stream correctly
    """
    import base64

    # Create mock response with application/octet-stream content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "application/octet-stream"

    # Create a GIF header (magic bytes)
    gif_header = b"GIF8" + b"\x00" + b"a"
    gif_content = gif_header + b"\x00" * 100  # Add some padding
    mock_response.content = gif_content

    # Test with .gif URL
    image_url = "https://s3.amazonaws.com/bucket/image.gif"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert content_type == "image/gif"
    assert base64_bytes == base64.b64encode(gif_content).decode("utf-8")


def test_bedrock_sends_an_mp4_link_served_as_octet_stream_as_a_video_block() -> None:
    video_url: Final = f"https://8.8.8.8/{uuid.uuid4()}"

    with respx.mock as router:
        router.get(video_url).respond(200, content=_MP4_BYTES, headers={"content-type": "application/octet-stream"})
        block: Final = BedrockImageProcessor.process_image_sync(video_url)

    assert block == {"video": {"source": {"bytes": base64.b64encode(_MP4_BYTES).decode()}, "format": "mp4"}}


def test_bedrock_image_processor_content_type_with_query_params():
    """
    Test that _post_call_image_processing correctly extracts extension from URL with query parameters
    """
    import base64

    # Create mock response with binary/octet-stream content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    # Create a WebP header (magic bytes)
    webp_header = b"RIFF" + b"\x00\x00\x00\x00" + b"WEBP"
    webp_content = webp_header + b"\x00" * 100  # Add some padding
    mock_response.content = webp_content

    # Test with URL containing query parameters (common in S3 signed URLs)
    image_url = "https://s3.amazonaws.com/bucket/image.webp?AWSAccessKeyId=123&Expires=456&Signature=789"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert content_type == "image/webp"
    assert base64_bytes == base64.b64encode(webp_content).decode("utf-8")


def test_bedrock_image_processor_content_type_normal_header():
    """
    Test that _post_call_image_processing works normally when content-type is correctly set
    """
    import base64

    # Create mock response with correct content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "image/png"

    # Create a PNG header
    png_header = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"
    png_content = png_header + b"\x00" * 100
    mock_response.content = png_content

    image_url = "https://example.com/test-image.png"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert content_type == "image/png"
    assert base64_bytes == base64.b64encode(png_content).decode("utf-8")


def test_bedrock_image_processor_content_type_fallback_failure():
    """
    Test that _post_call_image_processing raises ValueError when all fallback methods fail
    """
    # Create mock response with binary/octet-stream content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    # Create content with unrecognizable image format
    mock_response.content = b"\x00" * 100

    # Test with URL without recognizable extension
    image_url = "https://example.com/unknown-file"

    with pytest.raises(ValueError, match="Unable to determine content type from URL: https") as excinfo:
        BedrockImageProcessor._post_call_image_processing(mock_response, image_url)

    assert "Unable to determine content type" in str(excinfo.value)


def test_bedrock_image_processor_content_type_jpeg_variants():
    """
    Test that _post_call_image_processing handles both .jpg and .jpeg extensions correctly
    """
    # Create mock response with binary/octet-stream
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    jpeg_header = b"\xff\xd8\xff"
    jpeg_content = jpeg_header + b"\x00" * 100
    mock_response.content = jpeg_content

    # Test with .jpg extension
    image_url_jpg = "https://example.com/photo.jpg"
    _, content_type_jpg = BedrockImageProcessor._post_call_image_processing(mock_response, image_url_jpg)
    assert content_type_jpg == "image/jpeg"

    # Test with .jpeg extension
    image_url_jpeg = "https://example.com/photo.jpeg"
    _, content_type_jpeg = BedrockImageProcessor._post_call_image_processing(mock_response, image_url_jpeg)
    assert content_type_jpeg == "image/jpeg"


def test_bedrock_image_processor_content_type_pdf_document():
    """
    Test that _post_call_image_processing handles PDF documents correctly
    when content-type is binary/octet-stream
    """
    import base64

    # Create mock response with binary/octet-stream content-type
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    # Create a PDF header (magic bytes: %PDF)
    pdf_header = b"%PDF-1.4"
    pdf_content = pdf_header + b"\x00" * 100
    mock_response.content = pdf_content

    # Test with .pdf URL
    pdf_url = "https://s3.amazonaws.com/bucket/document.pdf"
    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, pdf_url)

    assert content_type == "application/pdf"
    assert base64_bytes == base64.b64encode(pdf_content).decode("utf-8")


def test_bedrock_image_processor_content_type_document_formats():
    """
    Test that _post_call_image_processing handles various document formats
    """

    # Create mock response
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "application/octet-stream"
    mock_response.content = b"\x00" * 100

    # Test various document formats
    test_cases = [
        ("https://example.com/doc.pdf", "application/pdf"),
        ("https://example.com/sheet.csv", "text/csv"),
        (
            "https://example.com/doc.docx",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ),
        (
            "https://example.com/sheet.xlsx",
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ),
        ("https://example.com/page.html", "text/html"),
        ("https://example.com/readme.txt", "text/plain"),
    ]

    for url, expected_mime in test_cases:
        _, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, url)
        assert content_type == expected_mime, f"Expected {expected_mime} for {url}, got {content_type}"


def test_bedrock_image_processor_content_type_s3_pdf_with_query():
    """
    Test that _post_call_image_processing handles S3 PDF with query parameters
    """
    import base64

    # Create mock response
    mock_response = MagicMock()
    mock_response.headers.get.return_value = "binary/octet-stream"

    pdf_content = b"%PDF-1.4" + b"\x00" * 100
    mock_response.content = pdf_content

    # S3 signed URL with query parameters
    s3_url = "https://my-bucket.s3.us-east-1.amazonaws.com/documents/report.pdf?AWSAccessKeyId=AKIAIOSFODNN7EXAMPLE&Expires=1234567890&Signature=abcdef123456"

    base64_bytes, content_type = BedrockImageProcessor._post_call_image_processing(mock_response, s3_url)

    assert content_type == "application/pdf"
    assert base64_bytes == base64.b64encode(pdf_content).decode("utf-8")


def test_bedrock_tools_pt_empty_description():
    """
    Test that _bedrock_tools_pt handles empty string descriptions correctly.

    When a tool has an empty string description, Bedrock doesn't accept it,
    so the function should fall back to using the function name as the description.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "",  # Empty string description
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        }
                    },
                    "required": ["location"],
                },
            },
        }
    ]

    result = _bedrock_tools_pt(tools=tools)

    # Verify that the result is a list with one tool
    assert len(result) == 1

    # Verify that the description falls back to the function name
    tool_spec = result[0].get("toolSpec")
    assert tool_spec is not None
    assert tool_spec.get("name") == "get_weather"
    assert tool_spec.get("description") == "get_weather"


def test_bedrock_create_bedrock_block_deterministic_document_hash():
    """
    Test that _create_bedrock_block generates deterministic document names
    based on content hash. Same content should produce same hash.
    """
    import base64

    # Create PDF content
    pdf_content = b"%PDF-1.4\nSome PDF content here" + b"\x00" * 100
    base64_content = base64.b64encode(pdf_content).decode("utf-8")

    # Create two blocks with same content
    block1 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="application/pdf", image_format="pdf"
    )
    block2 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="application/pdf", image_format="pdf"
    )

    # Both should have the same document name
    assert block1.get("document") is not None
    assert block2.get("document") is not None
    assert block1["document"]["name"] == block2["document"]["name"]
    assert "DocumentPDFmessages_" in block1["document"]["name"]


def test_bedrock_create_bedrock_block_different_content_different_hash():
    """
    Test that different content produces different document hashes.
    """
    import base64

    # Create two different PDF contents
    pdf_content1 = b"%PDF-1.4\nFirst PDF content" + b"\x00" * 100
    pdf_content2 = b"%PDF-1.4\nSecond PDF content" + b"\x00" * 100

    base64_content1 = base64.b64encode(pdf_content1).decode("utf-8")
    base64_content2 = base64.b64encode(pdf_content2).decode("utf-8")

    # Create blocks
    block1 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content1}, mime_type="application/pdf", image_format="pdf"
    )
    block2 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content2}, mime_type="application/pdf", image_format="pdf"
    )

    # Should have different document names
    assert block1["document"]["name"] != block2["document"]["name"]


def test_bedrock_create_bedrock_block_normalized_base64():
    """
    Test that different base64 formatting (with/without whitespace)
    produces the same hash due to normalization.
    """
    import base64

    pdf_content = b"%PDF-1.4\nTest content" + b"\x00" * 100
    base64_content = base64.b64encode(pdf_content).decode("utf-8")

    # Create versions with different whitespace
    base64_with_newlines = "\n".join([base64_content[i : i + 64] for i in range(0, len(base64_content), 64)])
    base64_with_spaces = " ".join([base64_content[i : i + 32] for i in range(0, len(base64_content), 32)])

    # Create blocks
    block1 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="application/pdf", image_format="pdf"
    )
    block2 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_with_newlines},
        mime_type="application/pdf",
        image_format="pdf",
    )
    block3 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_with_spaces},
        mime_type="application/pdf",
        image_format="pdf",
    )

    # All should have the same document name due to normalization
    assert block1["document"]["name"] == block2["document"]["name"]
    assert block1["document"]["name"] == block3["document"]["name"]


def test_bedrock_create_bedrock_block_large_file_sampling():
    """
    Test that files larger than 64KB use sampling correctly and
    different lengths produce different hashes.
    """
    import base64

    # Create two large files with same first 64KB but different total lengths
    first_64kb = b"%PDF-1.4\n" + b"A" * (64 * 1024)
    large_content1 = first_64kb + b"X" * 1024  # 65KB
    large_content2 = first_64kb + b"Y" * 2048  # 66KB

    base64_content1 = base64.b64encode(large_content1).decode("utf-8")
    base64_content2 = base64.b64encode(large_content2).decode("utf-8")

    # Create blocks
    block1 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content1}, mime_type="application/pdf", image_format="pdf"
    )
    block2 = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content2}, mime_type="application/pdf", image_format="pdf"
    )

    # Should have different names because total length is different
    assert block1["document"]["name"] != block2["document"]["name"]


def test_bedrock_create_bedrock_block_very_large_file():
    """
    Test that very large files (>64KB) are handled correctly.
    """
    import base64

    # Create a large file (100KB)
    large_content = b"%PDF-1.4\n" + b"X" * (100 * 1024)
    base64_content = base64.b64encode(large_content).decode("utf-8")

    # Create block
    block = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="application/pdf", image_format="pdf"
    )

    # Should have a valid document name
    assert block.get("document") is not None
    assert "DocumentPDFmessages_" in block["document"]["name"]
    assert block["document"]["format"] == "pdf"


def test_bedrock_create_bedrock_block_image_type():
    """
    Test that image types still work correctly (no document name).
    """
    import base64

    # Create PNG content
    png_header = b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a"
    png_content = png_header + b"\x00" * 100
    base64_content = base64.b64encode(png_content).decode("utf-8")

    # Create block
    block = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="image/png", image_format="png"
    )

    # Should be an image block, not a document block
    assert block.get("image") is not None
    assert block.get("document") is None
    assert block["image"]["format"] == "png"


def test_bedrock_create_bedrock_block_video_type():
    """
    Test that video types still work correctly (no document name).
    """
    import base64

    # Create MP4 content
    mp4_content = b"\x00\x00\x00\x20\x66\x74\x79\x70" + b"\x00" * 100
    base64_content = base64.b64encode(mp4_content).decode("utf-8")

    # Create block
    block = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="video/mp4", image_format="mp4"
    )

    # Should be a video block, not a document block
    assert block.get("video") is not None
    assert block.get("document") is None
    assert block["video"]["format"] == "mp4"


def test_bedrock_create_bedrock_block_document_name_format():
    """
    Test that document names follow the expected format:
    DocumentPDFmessages_{16_char_hash}_{format}
    """
    import base64
    import re

    pdf_content = b"%PDF-1.4\nTest content" + b"\x00" * 100
    base64_content = base64.b64encode(pdf_content).decode("utf-8")

    block = BedrockImageProcessor._create_bedrock_block(
        source={"bytes": base64_content}, mime_type="application/pdf", image_format="pdf"
    )

    document_name = block["document"]["name"]

    # Check format: DocumentPDFmessages_{16_hex_chars}_{format}
    pattern = r"^DocumentPDFmessages_[0-9a-f]{16}_pdf$"
    assert re.match(pattern, document_name), f"Document name format mismatch: {document_name}"


def test_bedrock_create_bedrock_block_different_document_formats():
    """
    Test that different document formats (PDF, CSV, DOCX) are handled correctly.
    """
    import base64

    test_cases = [
        (b"%PDF-1.4\nContent", "application/pdf", "pdf"),
        (b"col1,col2\nval1,val2", "text/csv", "csv"),
        (
            b"PK\x03\x04",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
    ]

    for content, mime_type, format_type in test_cases:
        base64_content = base64.b64encode(content + b"\x00" * 100).decode("utf-8")
        block = BedrockImageProcessor._create_bedrock_block(
            source={"bytes": base64_content}, mime_type=mime_type, image_format=format_type
        )

        assert block.get("document") is not None
        assert f"DocumentPDFmessages_" in block["document"]["name"]
        assert block["document"]["name"].endswith(f"_{format_type}")
        assert block["document"]["format"] == format_type


_S3_MEDIA_MODEL: Final = "us.amazon.nova-2-lite-v1:0"
_S3_BUCKET_OWNER: Final = "111122223333"


async def _converse_user_content(part: Mapping[str, object], run_async: bool) -> Sequence[BedrockContentBlock]:
    messages: Final = [{"role": "user", "content": [{"type": "text", "text": "Describe this."}, part]}]
    with respx.mock:
        converted: Final = (
            await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
                messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock"
            )
            if run_async
            else _bedrock_converse_messages_pt(messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock")
        )
    return converted[0]["content"][1:]


def _s3_source(uri: str, bucket_owner: str | None = None) -> Mapping[str, object]:
    return {"s3Location": {"uri": uri} if bucket_owner is None else {"uri": uri, "bucketOwner": bucket_owner}}


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("part", "expected"),
    [
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/dir/cat.png"}},
            {"image": {"format": "png", "source": _s3_source("s3://media-bucket/dir/cat.png")}},
            id="image-format-from-extension",
        ),
        pytest.param(
            {"type": "image_url", "image_url": "s3://media-bucket/dir/CAT.JPG"},
            {"image": {"format": "jpeg", "source": _s3_source("s3://media-bucket/dir/CAT.JPG")}},
            id="string-url-uppercase-extension",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/dir/cat.jpg"}},
            {"image": {"format": "jpeg", "source": _s3_source("s3://media-bucket/dir/cat.jpg")}},
            id="jpg-is-jpeg",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/dir/CAT.PNG"}},
            {"image": {"format": "png", "source": _s3_source("s3://media-bucket/dir/CAT.PNG")}},
            id="uppercase-image-extension",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/clips/DEMO.MOV"}},
            {"video": {"format": "mov", "source": _s3_source("s3://media-bucket/clips/DEMO.MOV")}},
            id="uppercase-video-extension",
        ),
        pytest.param(
            {
                "type": "image_url",
                "image_url": {"url": "s3://media-bucket/dir/cat.png", "bucket_owner": _S3_BUCKET_OWNER},
            },
            {"image": {"format": "png", "source": _s3_source("s3://media-bucket/dir/cat.png", _S3_BUCKET_OWNER)}},
            id="bucket-owner",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/dir/cat.png", "format": "image/webp"}},
            {"image": {"format": "webp", "source": _s3_source("s3://media-bucket/dir/cat.png")}},
            id="explicit-format-wins",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/base64/cat.png"}},
            {"image": {"format": "png", "source": _s3_source("s3://media-bucket/base64/cat.png")}},
            id="base64-in-key",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/clips/demo.mp4"}},
            {"video": {"format": "mp4", "source": _s3_source("s3://media-bucket/clips/demo.mp4")}},
            id="video",
        ),
        pytest.param(
            {"type": "image_url", "image_url": {"url": "s3://media-bucket/clips/demo.mov"}},
            {"video": {"format": "mov", "source": _s3_source("s3://media-bucket/clips/demo.mov")}},
            id="video-extension-is-the-bedrock-format",
        ),
        pytest.param(
            {"type": "file", "file": {"file_id": "s3://media-bucket/dir/cat.png", "bucket_owner": _S3_BUCKET_OWNER}},
            {"image": {"format": "png", "source": _s3_source("s3://media-bucket/dir/cat.png", _S3_BUCKET_OWNER)}},
            id="file-id",
        ),
    ],
)
async def test_bedrock_converse_s3_media_is_sent_as_an_s3_location_without_a_download(
    part: Mapping[str, object], expected: Mapping[str, object], run_async: bool
):
    assert await _converse_user_content(part, run_async) == [expected]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("declared", "block", "converse_format"),
    [
        pytest.param("image/jpg", "image", "jpeg", id="image-jpg"),
        pytest.param("IMAGE/PNG", "image", "png", id="upper-case"),
        pytest.param("image/png; charset=binary", "image", "png", id="image-with-parameter"),
        pytest.param("video/quicktime", "video", "mov", id="quicktime"),
        pytest.param("video/x-matroska", "video", "mkv", id="matroska"),
        pytest.param("video/x-flv", "video", "flv", id="flv"),
        pytest.param("video/x-ms-wmv", "video", "wmv", id="wmv"),
        pytest.param("video/3gpp", "video", "three_gp", id="3gpp"),
    ],
)
async def test_bedrock_converse_s3_media_format_accepts_a_registered_mime_type(
    declared: str, block: str, converse_format: str, run_async: bool
):
    uri: Final = "s3://media-bucket/uploads/7f3a9c"

    content: Final = await _converse_user_content(
        {"type": "image_url", "image_url": {"url": uri, "format": declared}}, run_async
    )

    assert content == [{block: {"format": converse_format, "source": _s3_source(uri)}}]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
async def test_bedrock_converse_s3_3gp_key_uses_the_converse_format_name(run_async: bool):
    uri: Final = "s3://media-bucket/clips/demo.3gp"

    content: Final = await _converse_user_content({"type": "image_url", "image_url": {"url": uri}}, run_async)

    assert content == [{"video": {"format": "three_gp", "source": _s3_source(uri)}}]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
async def test_bedrock_converse_s3_text_with_a_charset_is_a_txt_document(run_async: bool):
    uri: Final = "s3://media-bucket/docs/7f3a9c"

    content: Final = await _converse_user_content(
        {"type": "file", "file": {"file_id": uri, "format": "text/plain; charset=utf-8"}}, run_async
    )

    assert content[0]["document"]["format"] == "txt"
    assert content[0]["document"]["source"] == _s3_source(uri)


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
async def test_bedrock_converse_s3_pdf_is_a_document_named_after_its_uri(run_async: bool):
    report: Final = "s3://media-bucket/docs/report.pdf"
    invoice: Final = "s3://media-bucket/docs/invoice.pdf"

    report_content: Final = await _converse_user_content({"type": "file", "file": {"file_id": report}}, run_async)
    report_again: Final = await _converse_user_content({"type": "file", "file": {"file_id": report}}, run_async)
    invoice_content: Final = await _converse_user_content({"type": "file", "file": {"file_id": invoice}}, run_async)

    report_name: Final = report_content[0]["document"]["name"]
    assert report_content == [{"document": {"format": "pdf", "name": report_name, "source": _s3_source(report)}}]
    assert re.fullmatch(r"DocumentPDFmessages_[0-9a-f]{16}_pdf", report_name)
    assert report_again == report_content
    assert invoice_content[0]["document"]["name"] != report_name


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("uri", ["s3://media-bucket/docs/notes.md", "s3://media-bucket/docs/NOTES.markdown"])
async def test_bedrock_converse_s3_markdown_without_a_format_is_an_md_document(uri: str, run_async: bool):
    content: Final = await _converse_user_content({"type": "file", "file": {"file_id": uri}}, run_async)

    assert [{**block, "document": {**block["document"], "name": "-"}} for block in content] == [
        {"document": {"format": "md", "name": "-", "source": _s3_source(uri)}}
    ]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("uri", ["s3://media-bucket/uploads/7f3a9c", "s3://media-bucket/uploads/blob.unknownext"])
async def test_bedrock_converse_s3_media_without_a_known_extension_or_format_is_a_bad_request(
    uri: str, run_async: bool
):
    with pytest.raises(litellm.BadRequestError) as excinfo:
        await _converse_user_content({"type": "image_url", "image_url": {"url": uri}}, run_async)

    assert uri in excinfo.value.message
    assert "`format`" in excinfo.value.message


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize(
    ("image_url", "named_format"),
    [
        pytest.param({"url": "s3://media-bucket/scans/page.tiff"}, "page.tiff", id="tiff-key"),
        pytest.param(
            {"url": "s3://media-bucket/scans/page.png", "format": "image/tiff"}, "image/tiff", id="tiff-format"
        ),
        pytest.param({"url": "s3://media-bucket/voice/note.mp3"}, "audio/mpeg", id="mp3-key"),
        pytest.param(
            {"url": "s3://media-bucket/voice/note.bin", "format": "audio/mp4"}, "audio/mp4", id="audio-format"
        ),
    ],
)
async def test_bedrock_converse_s3_media_in_a_format_bedrock_does_not_take_is_a_bad_request(
    image_url: Mapping[str, str], named_format: str, run_async: bool
):
    with pytest.raises(litellm.BadRequestError) as excinfo:
        await _converse_user_content({"type": "image_url", "image_url": image_url}, run_async)

    assert image_url["url"] in excinfo.value.message
    assert named_format in excinfo.value.message


_PNG_BASE64: Final = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII="


def _owned_image_url_part(url: str, bucket_owner: object) -> Mapping[str, object]:
    return {"type": "image_url", "image_url": {"url": url, "bucket_owner": bucket_owner}}


def _owned_file_part(url: str, bucket_owner: object) -> Mapping[str, object]:
    return {"type": "file", "file": {"file_id": url, "bucket_owner": bucket_owner}}


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("bucket_owner", [111122223333, ["111122223333"], ""], ids=["int", "list", "empty-string"])
@pytest.mark.parametrize("part_for", [_owned_image_url_part, _owned_file_part], ids=["image-url", "file"])
async def test_bedrock_converse_s3_media_with_a_bucket_owner_that_is_not_an_account_id_is_a_bad_request(
    part_for: Callable[[str, object], Mapping[str, object]], bucket_owner: object, run_async: bool
):
    with pytest.raises(litellm.BadRequestError) as excinfo:
        await _converse_user_content(part_for("s3://media-bucket/dir/cat.png", bucket_owner), run_async)

    assert "`bucket_owner`" in excinfo.value.message
    assert "s3://media-bucket/dir/cat.png" in excinfo.value.message


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("part_for", [_owned_image_url_part, _owned_file_part], ids=["image-url", "file"])
async def test_bedrock_converse_ignores_a_bucket_owner_on_media_that_is_not_on_s3(
    part_for: Callable[[str, object], Mapping[str, object]], run_async: bool
):
    content: Final = await _converse_user_content(
        part_for(f"data:image/png;base64,{_PNG_BASE64}", 111122223333), run_async
    )

    assert content == [{"image": {"format": "png", "source": {"bytes": _PNG_BASE64}}}]


@pytest.mark.parametrize(
    "part",
    [
        pytest.param(
            {
                "type": "image_url",
                "image_url": {"url": "s3://media-bucket/dir/cat.png", "bucket_owner": _S3_BUCKET_OWNER},
            },
            id="image-url",
        ),
        pytest.param(
            {"type": "file", "file": {"file_id": "s3://media-bucket/dir/cat.png", "bucket_owner": _S3_BUCKET_OWNER}},
            id="file",
        ),
    ],
)
def test_bedrock_converse_tool_result_s3_media_keeps_its_bucket_owner(part: Mapping[str, object]):
    messages: Final = [
        {"role": "user", "content": "Describe the screenshot."},
        {"tool_call_id": "tooluse_s3_1", "role": "tool", "name": "fetch_screenshot", "content": [part]},
    ]

    with respx.mock:
        converted: Final = _bedrock_converse_messages_pt(
            messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock"
        )

    assert converted[-1]["content"][-1]["toolResult"]["content"] == [
        {"image": {"format": "png", "source": _s3_source("s3://media-bucket/dir/cat.png", _S3_BUCKET_OWNER)}}
    ]


_OCTET_STREAM_MP4_URL: Final = "https://8.8.8.8/clip"
_NON_S3_TOOL_RESULT_VIDEOS: Final = (
    pytest.param({"type": "file", "file": {"file_data": "data:video/mp4;base64,AAAAGGZ0eXBtcDQy"}}, id="inline-file"),
    pytest.param({"type": "image_url", "image_url": {"url": _OCTET_STREAM_MP4_URL}}, id="octet-stream-mp4-link"),
)


async def _converse_tool_result_content(
    part: Mapping[str, object], run_async: bool, drop_params: bool
) -> Sequence[Mapping[str, object]]:
    messages: Final = [
        {"role": "user", "content": "Describe the clip."},
        {
            "tool_call_id": "tooluse_video_1",
            "role": "tool",
            "name": "fetch_clip",
            "content": [{"type": "text", "text": "clip:"}, part],
        },
    ]
    with respx.mock(assert_all_called=False) as router:
        router.get(_OCTET_STREAM_MP4_URL).respond(
            200, content=_MP4_BYTES, headers={"content-type": "application/octet-stream"}
        )
        converted: Final = (
            await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
                messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock", drop_params=drop_params
            )
            if run_async
            else _bedrock_converse_messages_pt(
                messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock", drop_params=drop_params
            )
        )
    return converted[-1]["content"][-1]["toolResult"]["content"]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
async def test_bedrock_converse_tool_result_s3_video_is_forwarded(run_async: bool):
    content: Final = await _converse_tool_result_content(
        {"type": "file", "file": {"file_id": "s3://media-bucket/clips/demo.mp4"}}, run_async, drop_params=False
    )

    assert content == [
        {"text": "clip:"},
        {"video": {"format": "mp4", "source": _s3_source("s3://media-bucket/clips/demo.mp4")}},
    ]


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("part", _NON_S3_TOOL_RESULT_VIDEOS)
async def test_bedrock_converse_tool_result_video_not_on_s3_is_a_bad_request(
    part: Mapping[str, object], run_async: bool
):
    with pytest.raises(litellm.BadRequestError) as excinfo:
        await _converse_tool_result_content(part, run_async, drop_params=False)

    assert "drop_params=True" in excinfo.value.message


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("part", _NON_S3_TOOL_RESULT_VIDEOS)
async def test_drop_params_drops_a_bedrock_tool_result_video_not_on_s3(part: Mapping[str, object], run_async: bool):
    content: Final = await _converse_tool_result_content(part, run_async, drop_params=True)

    assert content == [{"text": "clip:"}]


@pytest.mark.parametrize("bucket_owner", [111122223333, ""], ids=["int", "empty-string"])
@pytest.mark.parametrize("part_for", [_owned_image_url_part, _owned_file_part], ids=["image-url", "file"])
def test_bedrock_converse_tool_result_s3_media_with_a_bucket_owner_that_is_not_an_account_id_is_a_bad_request(
    part_for: Callable[[str, object], Mapping[str, object]], bucket_owner: object
):
    messages: Final = [
        {"role": "user", "content": "Describe the screenshot."},
        {
            "tool_call_id": "tooluse_s3_1",
            "role": "tool",
            "name": "fetch_screenshot",
            "content": [part_for("s3://media-bucket/dir/cat.png", bucket_owner)],
        },
    ]

    with respx.mock, pytest.raises(litellm.BadRequestError) as excinfo:
        _bedrock_converse_messages_pt(messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock")

    assert "`bucket_owner`" in excinfo.value.message


@pytest.mark.parametrize("run_async", [False, True], ids=["sync", "async"])
async def test_bedrock_converse_assistant_s3_image_is_sent_as_an_s3_location(run_async: bool):
    messages: Final = [
        {"role": "user", "content": "Draw a cat."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "s3://media-bucket/dir/cat.png",
                        "format": "image/webp",
                        "bucket_owner": _S3_BUCKET_OWNER,
                    },
                }
            ],
        },
        {"role": "user", "content": "Make it bigger."},
    ]

    with respx.mock:
        converted: Final = (
            await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
                messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock"
            )
            if run_async
            else _bedrock_converse_messages_pt(messages=messages, model=_S3_MEDIA_MODEL, llm_provider="bedrock")
        )

    assert converted[1]["content"] == [
        {"image": {"format": "webp", "source": _s3_source("s3://media-bucket/dir/cat.png", _S3_BUCKET_OWNER)}}
    ]


def test_bedrock_nova_web_search_options_mapping():
    """
    Test that web_search_options is correctly mapped to Nova grounding.

    This follows the LiteLLM pattern for web search where:
    - Vertex AI maps web_search_options to {"googleSearch": {}}
    - Anthropic maps web_search_options to {"type": "web_search_20250305", ...}
    - Nova should map web_search_options to {"systemTool": {"name": "nova_grounding"}}
    """
    from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

    config = AmazonConverseConfig()

    # Test basic mapping for Nova model
    result = config._map_web_search_options({}, "amazon.nova-pro-v1:0")

    assert result is not None
    system_tool = result.get("systemTool")
    assert system_tool is not None
    assert system_tool["name"] == "nova_grounding"

    # Test with search_context_size (should be ignored for Nova)
    result2 = config._map_web_search_options({"search_context_size": "high"}, "us.amazon.nova-premier-v1:0")

    assert result2 is not None
    system_tool2 = result2.get("systemTool")
    assert system_tool2 is not None
    assert system_tool2["name"] == "nova_grounding"
    # Nova doesn't support search_context_size, so it's just ignored


def test_bedrock_tools_pt_does_not_handle_system_tool():
    """
    Verify that _bedrock_tools_pt does NOT handle system_tool format.

    System tools (nova_grounding) should be added via web_search_options,
    not via the tools parameter directly.
    """

    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    # Regular function tools should still work
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                    "required": ["location"],
                },
            },
        }
    ]

    result = _bedrock_tools_pt(tools=tools)

    assert len(result) == 1
    tool_spec = result[0].get("toolSpec")
    assert tool_spec is not None
    assert tool_spec["name"] == "get_weather"


def test_bedrock_tools_pt_drops_unmappable_responses_builtin_tools():
    """
    Regression for LIT-3858: Responses built-in tools (image_generation, namespace,
    tool_search, custom) have no Bedrock toolSpec equivalent. They must be dropped, not
    emitted as junk ``litellm_unnamed_tool_N`` toolSpecs the model can hallucinate calls to.
    Mappable ``function`` and Anthropic ``input_schema`` tools must survive untouched.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    tools = [
        {
            "type": "function",
            "function": {
                "name": "noop",
                "description": "x",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {"type": "image_generation", "output_format": "png"},
        {"type": "namespace", "name": "grp", "description": "g", "tools": []},
        {"type": "custom", "name": "free_form"},
    ]

    result = _bedrock_tools_pt(tools=tools, model="anthropic.claude-sonnet-4-5-20250929-v1:0")

    names = [block["toolSpec"]["name"] for block in result if "toolSpec" in block]
    assert names == ["noop"]
    assert not any(name.startswith("litellm_unnamed_tool_") for name in names)


def test_bedrock_tools_pt_keeps_anthropic_input_schema_tools():
    """
    The drop guard for unmappable tools must not regress Anthropic Messages format tools,
    which carry an ``input_schema`` instead of an OpenAI ``function`` key.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    tools = [
        {
            "type": "image_generation",
            "output_format": "png",
        },
        {
            "name": "lookup",
            "description": "look something up",
            "input_schema": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
            },
        },
    ]

    result = _bedrock_tools_pt(tools=tools, model="anthropic.claude-sonnet-4-5-20250929-v1:0")

    names = [block["toolSpec"]["name"] for block in result if "toolSpec" in block]
    assert names == ["lookup"]


def test_convert_to_anthropic_tool_result_image_with_cache_control():
    """
    Test that cache_control is properly applied to image content in tool results.
    This tests the functionality added in the uncommitted changes where
    add_cache_control_to_content is called for image_url content types.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_anthropic_tool_result,
    )

    # Test with base64 image data URI
    message = {
        "role": "tool",
        "tool_call_id": "call_test_123",
        "content": [
            {
                "type": "text",
                "text": "Here is the image you requested:",
            },
            {
                "type": "image_url",
                "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/2wBDAAgGBgcGBQ",
                "cache_control": {"type": "ephemeral"},
            },
        ],
    }

    result = convert_to_anthropic_tool_result(message)

    # Verify the result structure
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "call_test_123"
    assert isinstance(result["content"], list)
    assert len(result["content"]) == 2

    # Verify text content
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "Here is the image you requested:"

    # Verify image content with cache_control
    assert result["content"][1]["type"] == "image"
    assert result["content"][1]["source"]["type"] == "base64"
    assert result["content"][1]["source"]["media_type"] == "image/jpeg"
    assert "cache_control" in result["content"][1]
    assert result["content"][1]["cache_control"]["type"] == "ephemeral"


def test_convert_to_anthropic_tool_result_image_without_cache_control():
    """
    Test that images without cache_control in tool results work correctly.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_anthropic_tool_result,
    )

    message = {
        "role": "tool",
        "tool_call_id": "call_test_456",
        "content": [
            {
                "type": "image_url",
                "image_url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAUA",
            },
        ],
    }

    result = convert_to_anthropic_tool_result(message)

    # Verify the result structure
    assert result["type"] == "tool_result"
    assert result["tool_use_id"] == "call_test_456"
    assert isinstance(result["content"], list)
    assert len(result["content"]) == 1

    # Verify image content without cache_control (cache_control will be None if not set)
    assert result["content"][0]["type"] == "image"
    assert result["content"][0]["source"]["type"] == "base64"
    assert result["content"][0]["source"]["media_type"] == "image/png"
    assert result["content"][0].get("cache_control") is None


def test_convert_to_anthropic_tool_result_mixed_content_with_cache_control():
    """
    Test tool results with mixed content types (text and image) where only some have cache_control.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_anthropic_tool_result,
    )

    message = {
        "role": "tool",
        "tool_call_id": "call_test_789",
        "content": [
            {
                "type": "text",
                "text": "First image:",
                "cache_control": {"type": "ephemeral"},
            },
            {
                "type": "image_url",
                "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg",
                "cache_control": {"type": "ephemeral"},
            },
            {
                "type": "text",
                "text": "Second image (no cache):",
            },
            {
                "type": "image_url",
                "image_url": "data:image/png;base64,iVBORw0KGgo",
            },
        ],
    }

    result = convert_to_anthropic_tool_result(message)

    assert result["type"] == "tool_result"
    assert isinstance(result["content"], list)
    assert len(result["content"]) == 4

    # First text with cache_control
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["cache_control"]["type"] == "ephemeral"

    # First image with cache_control
    assert result["content"][1]["type"] == "image"
    assert result["content"][1]["cache_control"]["type"] == "ephemeral"

    # Second text without cache_control (cache_control will be None if not set)
    assert result["content"][2]["type"] == "text"
    assert result["content"][2].get("cache_control") is None

    # Second image without cache_control (cache_control will be None if not set)
    assert result["content"][3]["type"] == "image"
    assert result["content"][3].get("cache_control") is None


def test_convert_to_anthropic_tool_result_image_url_as_http():
    """
    Test that HTTP/HTTPS URLs with cache_control are handled correctly.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        convert_to_anthropic_tool_result,
    )

    message = {
        "role": "tool",
        "tool_call_id": "call_http_001",
        "content": [
            {
                "type": "image_url",
                "image_url": "https://example.com/image.jpg",
                "cache_control": {"type": "ephemeral"},
            },
        ],
    }

    result = convert_to_anthropic_tool_result(message)

    # Verify image is passed as URL reference with cache_control
    assert result["content"][0]["type"] == "image"
    assert result["content"][0]["source"]["type"] == "url"
    assert result["content"][0]["source"]["url"] == "https://example.com/image.jpg"
    assert result["content"][0]["cache_control"]["type"] == "ephemeral"


def test_anthropic_messages_pt_server_tool_use_passthrough():
    """
    Test that anthropic_messages_pt passes through server_tool_use and
    tool_search_tool_result blocks in assistant message content.

    These are Anthropic-native content types used for tool search functionality
    that need to be preserved when reconstructing multi-turn conversations.

    Fixes: https://github.com/BerriAI/litellm/issues/XXXXX
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "I need help with time information."},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01ABC123",
                    "name": "tool_search_tool_regex",
                    "input": {"query": ".*time.*"},
                },
                {
                    "type": "tool_search_tool_result",
                    "tool_use_id": "srvtoolu_01ABC123",
                    "content": {
                        "type": "tool_search_tool_search_result",
                        "tool_references": [{"type": "tool_reference", "tool_name": "get_time"}],
                    },
                },
                {"type": "text", "text": "I found the time tool. How can I help you?"},
            ],
        },
        {"role": "user", "content": "What's the time in New York?"},
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-5-20250929",
        llm_provider="anthropic",
    )

    # Verify we have 3 messages (user, assistant, user)
    assert len(result) == 3

    # Verify the assistant message content
    assistant_msg = result[1]
    assert assistant_msg["role"] == "assistant"
    assert isinstance(assistant_msg["content"], list)

    # Find the different content block types
    content_types = [block.get("type") for block in assistant_msg["content"]]

    # Verify server_tool_use block is preserved
    assert "server_tool_use" in content_types
    server_tool_use_block = next(b for b in assistant_msg["content"] if b.get("type") == "server_tool_use")
    assert server_tool_use_block["id"] == "srvtoolu_01ABC123"
    assert server_tool_use_block["name"] == "tool_search_tool_regex"
    assert server_tool_use_block["input"] == {"query": ".*time.*"}

    # Verify tool_search_tool_result block is preserved
    assert "tool_search_tool_result" in content_types
    tool_result_block = next(b for b in assistant_msg["content"] if b.get("type") == "tool_search_tool_result")
    assert tool_result_block["tool_use_id"] == "srvtoolu_01ABC123"
    assert tool_result_block["content"]["type"] == "tool_search_tool_search_result"
    assert tool_result_block["content"]["tool_references"][0]["tool_name"] == "get_time"

    # Verify text block is also preserved
    assert "text" in content_types
    text_block = next(b for b in assistant_msg["content"] if b.get("type") == "text")
    assert text_block["text"] == "I found the time tool. How can I help you?"


def test_bedrock_tools_unpack_defs_no_oom_with_nested_refs():
    """
    Regression test for issue #19098: unpack_defs() causes OOM with nested tool schemas.

    The old implementation had a "flatten defs" loop that would pre-expand each def
    using unpack_defs(), but since defs often reference each other, each subsequent
    call would copy already-expanded content, causing exponential memory growth.

    This test creates a schema with multiple nested $defs that reference each other
    to verify the fix prevents memory explosion while still correctly resolving refs.
    """
    import copy
    import sys

    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    # Schema with multiple nested $defs that reference each other
    # This pattern would cause OOM with the old "flatten defs" loop
    complex_nested_schema = {
        "type": "object",
        "properties": {
            "query": {"$ref": "#/$defs/Expression"},
        },
        "$defs": {
            "Expression": {
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": ["and", "or", "not", "comparison"],
                    },
                    "left": {"$ref": "#/$defs/Operand"},
                    "right": {"$ref": "#/$defs/Operand"},
                    "operator": {"$ref": "#/$defs/Operator"},
                },
            },
            "Operand": {
                "type": "object",
                "anyOf": [
                    {"$ref": "#/$defs/Literal"},
                    {"$ref": "#/$defs/FieldRef"},
                    {"$ref": "#/$defs/Expression"},  # Circular: Operand -> Expression -> Operand
                ],
            },
            "Literal": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "const": "literal"},
                    "value": {"$ref": "#/$defs/LiteralValue"},
                },
            },
            "LiteralValue": {
                "oneOf": [
                    {"type": "string"},
                    {"type": "number"},
                    {"type": "boolean"},
                    {"type": "null"},
                ],
            },
            "FieldRef": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "const": "field"},
                    "name": {"type": "string"},
                    "table": {"$ref": "#/$defs/TableRef"},
                },
            },
            "TableRef": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "alias": {"type": "string"},
                },
            },
            "Operator": {
                "type": "string",
                "enum": ["=", "!=", "<", ">", "<=", ">=", "LIKE", "IN"],
            },
        },
    }

    tools = [
        {
            "type": "function",
            "function": {
                "name": "execute_query",
                "description": "Execute a query with complex expressions",
                "parameters": complex_nested_schema,
            },
        }
    ]

    # Measure initial size
    def get_size(obj, seen=None):
        size = sys.getsizeof(obj)
        if seen is None:
            seen = set()
        obj_id = id(obj)
        if obj_id in seen:
            return 0
        seen.add(obj_id)
        if isinstance(obj, dict):
            size += sum([get_size(v, seen) for v in obj.values()])
            size += sum([get_size(k, seen) for k in obj.keys()])
        elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
            size += sum([get_size(i, seen) for i in obj])
        return size

    initial_size = get_size(tools)

    # Process through _bedrock_tools_pt - this should complete without OOM
    tools_copy = copy.deepcopy(tools)
    result = _bedrock_tools_pt(tools=tools_copy)

    final_size = get_size(result)

    # The expansion factor should be reasonable (< 100x), not exponential (35000x as in #19098)
    expansion_factor = final_size / initial_size
    assert expansion_factor < 100, (
        f"Memory expansion factor {expansion_factor:.1f}x is too high. "
        f"Initial: {initial_size} bytes, Final: {final_size} bytes"
    )

    # Verify the result is valid Bedrock tools format
    assert isinstance(result, list)
    assert len(result) == 1
    assert "toolSpec" in result[0]
    assert result[0]["toolSpec"]["name"] == "execute_query"

    # Verify $defs have been removed (Bedrock doesn't support them)
    tool_schema = result[0]["toolSpec"].get("inputSchema", {}).get("json", {})
    assert "$defs" not in tool_schema, "$defs should be removed after expansion"


def test_anthropic_messages_pt_file_block_cache_control_with_explicit_provider():
    """
    Test that cache_control on file-type content blocks is preserved
    when translating to Anthropic message format.
    Regression test for https://github.com/BerriAI/litellm/issues/23873
    """

    pdf_b64 = base64.b64encode(b"%PDF-1.4 fake pdf content").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "document.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                    },
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": "Summarize this document.",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        }
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-20250514",
        llm_provider="anthropic",
    )

    assert len(result) == 1
    content_blocks = result[0]["content"]
    assert len(content_blocks) == 2

    file_block = content_blocks[0]
    assert file_block["type"] == "document"
    assert "cache_control" in file_block, "cache_control should be preserved on file/document content blocks"
    assert file_block["cache_control"]["type"] == "ephemeral"

    text_block = content_blocks[1]
    assert text_block["type"] == "text"
    assert "cache_control" in text_block
    assert text_block["cache_control"]["type"] == "ephemeral"


def test_anthropic_messages_pt_file_block_without_cache_control():
    """
    Test that file blocks without cache_control still work correctly.
    """
    import base64

    pdf_b64 = base64.b64encode(b"%PDF-1.4 fake").decode()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "doc.pdf",
                        "file_data": f"data:application/pdf;base64,{pdf_b64}",
                    },
                },
            ],
        }
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-20250514",
        llm_provider="anthropic",
    )

    assert len(result) == 1
    file_block = result[0]["content"][0]
    assert file_block["type"] == "document"
    assert "cache_control" not in file_block


# ── _convert_to_bedrock_tool_call_invoke tests ──


def test_bedrock_tool_call_invoke_normal_single_tool():
    """Normal single tool call with valid JSON arguments."""
    tool_calls = [
        {
            "id": "call_abc123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "Boston, MA"}',
            },
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["toolUseId"] == "call_abc123"
    assert result[0]["toolUse"]["name"] == "get_weather"
    assert result[0]["toolUse"]["input"] == {"location": "Boston, MA"}


def test_bedrock_tool_call_invoke_empty_arguments():
    """Tool call with empty arguments produces an empty dict input."""
    tool_calls = [
        {
            "id": "call_empty",
            "type": "function",
            "function": {"name": "do_something", "arguments": ""},
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["input"] == {}


_BEDROCK_TOOL_USE_ID_RE = re.compile(r"^[a-zA-Z0-9_.:-]{1,64}$")


@pytest.mark.parametrize(
    "tool_call_id",
    [
        "call_" + "x" * 100,
        "call|with|pipes",
        "call_" + "y" * 60 + "|end",
        "call:ok.dots-and_under",
        "",
    ],
)
def test_bedrock_tool_use_id_is_sanitized_consistently_for_invoke_and_result(tool_call_id):
    """
    Regression test for https://github.com/BerriAI/litellm/issues/34239: client-minted
    tool_call ids longer than 64 chars or with chars outside [a-zA-Z0-9_.:-] made Bedrock
    return a 400. The invoke and result paths must produce the same valid toolUseId so the
    toolUse/toolResult pair still correlates.
    """
    invoke = _convert_to_bedrock_tool_call_invoke(
        [
            {
                "id": tool_call_id,
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"location": "Boston"}'},
            }
        ]
    )
    result = _convert_to_bedrock_tool_call_result(
        {"tool_call_id": tool_call_id, "role": "tool", "name": "get_weather", "content": "sunny"}
    )
    tool_use_id = invoke[0]["toolUse"]["toolUseId"]
    assert _BEDROCK_TOOL_USE_ID_RE.match(tool_use_id)
    assert result["toolResult"]["toolUseId"] == tool_use_id


def test_bedrock_tool_use_id_valid_ids_pass_through_unchanged():
    result = _convert_to_bedrock_tool_call_result(
        {"tool_call_id": "tooluse_Ab.c:1-2_3", "role": "tool", "name": "f", "content": "ok"}
    )
    assert result["toolResult"]["toolUseId"] == "tooluse_Ab.c:1-2_3"


def test_bedrock_tool_use_id_truncation_keeps_distinct_ids_distinct():
    prefix = "call_" + "z" * 70
    ids = {
        _convert_to_bedrock_tool_call_result(
            {"tool_call_id": f"{prefix}{suffix}", "role": "tool", "name": "f", "content": "ok"}
        )["toolResult"]["toolUseId"]
        for suffix in ("a", "b")
    }
    assert len(ids) == 2
    assert all(len(i) == 64 for i in ids)


def test_bedrock_tool_use_id_replaced_chars_do_not_collide_with_existing_ids():
    ids = {
        _convert_to_bedrock_tool_call_result({"tool_call_id": i, "role": "tool", "name": "f", "content": "ok"})[
            "toolResult"
        ]["toolUseId"]
        for i in ("call|x", "call_x")
    }
    assert len(ids) == 2


def test_bedrock_tool_call_invoke_concatenated_json_long_id_stays_within_limit():
    long_id = "call_" + "q" * 62
    result = _convert_to_bedrock_tool_call_invoke(
        [
            {
                "id": long_id,
                "type": "function",
                "function": {"name": "run", "arguments": '{"cmd":"a"}{"cmd":"b"}'},
            }
        ]
    )
    ids = [block["toolUse"]["toolUseId"] for block in result]
    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert all(_BEDROCK_TOOL_USE_ID_RE.match(i) for i in ids)


@pytest.mark.parametrize(
    ("tool_call_id", "expected"),
    [
        ("call|with|pipes", "call_with_pipes"),
        ("call:ok.dots", "call_ok_dots"),
        ("call_" + "x" * 100, "call_" + "x" * 100),
        ("toolu_01AbC-xyz", "toolu_01AbC-xyz"),
        ("", "tool_use_id"),
    ],
)
def test_anthropic_tool_use_id_keeps_pattern_only_rewrite_with_no_cap_or_hash(tool_call_id, expected):
    result = convert_to_anthropic_tool_result({"role": "tool", "tool_call_id": tool_call_id, "content": "ok"})
    assert result["tool_use_id"] == expected


def test_bedrock_tool_call_invoke_concatenated_json():
    """
    Tool call whose arguments contain multiple concatenated JSON objects
    (the bug from issue #20543) is split into separate Bedrock toolUse blocks.

    Bedrock Claude Sonnet 4.5 sometimes returns multiple tool call arguments
    concatenated in a single string like:
        '{"command":["curl",...]}{"command":["curl",...]}{"command":["curl",...]}'
    """
    tool_calls = [
        {
            "id": "tooluse_L7I3TewYAUhoheJZQEuwVN",
            "type": "function",
            "function": {
                "name": "shell",
                "arguments": (
                    '{"command": ["curl", "-i", "http://localhost:9009", "-m", "10"]}'
                    '{"command": ["curl", "-i", "http://localhost:9009/robots.txt", "-m", "5"]}'
                    '{"command": ["curl", "-i", "http://localhost:9009/sitemap.xml", "-m", "5"]}'
                ),
            },
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)

    # Should produce 3 separate toolUse blocks
    assert len(result) == 3

    # First block keeps original tool id
    assert result[0]["toolUse"]["toolUseId"] == "tooluse_L7I3TewYAUhoheJZQEuwVN"
    assert result[0]["toolUse"]["name"] == "shell"
    assert result[0]["toolUse"]["input"] == {"command": ["curl", "-i", "http://localhost:9009", "-m", "10"]}

    # Subsequent blocks get suffixed ids
    assert result[1]["toolUse"]["toolUseId"] == "tooluse_L7I3TewYAUhoheJZQEuwVN_1"
    assert result[1]["toolUse"]["name"] == "shell"
    assert result[1]["toolUse"]["input"] == {"command": ["curl", "-i", "http://localhost:9009/robots.txt", "-m", "5"]}

    assert result[2]["toolUse"]["toolUseId"] == "tooluse_L7I3TewYAUhoheJZQEuwVN_2"
    assert result[2]["toolUse"]["name"] == "shell"
    assert result[2]["toolUse"]["input"] == {"command": ["curl", "-i", "http://localhost:9009/sitemap.xml", "-m", "5"]}


def test_bedrock_tool_call_invoke_concatenated_json_with_cache_control():
    """
    When a tool call has cache_control AND concatenated JSON arguments,
    the cachePoint block is appended after the last split block.
    """
    tool_calls = [
        {
            "id": "call_cached",
            "type": "function",
            "cache_control": {"type": "default"},
            "function": {
                "name": "shell",
                "arguments": '{"a": 1}{"b": 2}',
            },
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)

    # 2 toolUse blocks + 1 cachePoint block
    assert len(result) == 3
    assert "toolUse" in result[0]
    assert "toolUse" in result[1]
    assert "cachePoint" in result[2]


def test_bedrock_tool_call_invoke_non_dict_arguments():
    """Arguments that parse to a non-dict (e.g. '""') produce empty dict input."""
    tool_calls = [
        {
            "id": "call_non_dict",
            "type": "function",
            "function": {"name": "tool", "arguments": '""'},
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["input"] == {}


def test_bedrock_tool_call_invoke_malformed_json_does_not_raise():
    """
    Regression for https://github.com/BerriAI/litellm/issues/18667.

    When the model emits malformed JSON in tool-call arguments (here a
    missing comma between keys), replaying that history must NOT raise
    `Unable to convert openai tool calls ... Expecting ',' delimiter`.
    It degrades to an empty-object input so the conversation can continue.
    """
    tool_calls = [
        {
            "id": "toolu_abc123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "Boston" "unit": "celsius"}',
            },
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["toolUseId"] == "toolu_abc123"
    assert result[0]["toolUse"]["name"] == "get_weather"
    assert result[0]["toolUse"]["input"] == {}


def test_bedrock_tool_call_invoke_salvages_valid_prefix_before_truncated_tail():
    """
    A valid leading object followed by a truncated tail keeps the valid
    object rather than dropping everything or raising.
    """
    tool_calls = [
        {
            "id": "call_partial",
            "type": "function",
            "function": {"name": "shell", "arguments": '{"cmd": "ls"}{"cmd":'},
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["input"] == {"cmd": "ls"}


def test_bedrock_tool_call_invoke_mixed_turn_survives_one_malformed_call():
    """
    Regression for LIT-4574: an assistant turn with several tool calls where only one
    has malformed/truncated arguments must keep the valid calls intact and degrade just
    the bad one to empty input, instead of killing the entire turn.
    """
    tool_calls = [
        {
            "id": "t_good",
            "type": "function",
            "function": {
                "name": "good_tool",
                "arguments": '{"item_type": "email", "item_id": "AAMkAD=="}',
            },
        },
        {
            "id": "t_bad",
            "type": "function",
            "function": {"name": "bad_tool", "arguments": '{"item_type": "email"'},
        },
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    tool_uses = [block["toolUse"] for block in result if "toolUse" in block]
    assert len(tool_uses) == 2
    by_name = {tool_use["name"]: tool_use for tool_use in tool_uses}
    assert by_name["good_tool"]["input"] == {"item_type": "email", "item_id": "AAMkAD=="}
    assert by_name["bad_tool"]["input"] == {}


def test_bedrock_tool_call_invoke_truncated_json_arguments():
    """
    Truncated tool call arguments (issue #35303) must not raise. A client replaying a
    partially streamed tool call would otherwise trigger a pre-network exception that the
    router maps to a retryable APIConnectionError and retries through the fallback graph.
    """
    tool_calls = [
        {
            "id": "tooluse_MAh2QLVjBRkvi5QJkLQ08V",
            "type": "function",
            "function": {
                "name": "replace_note_content",
                "arguments": '{"note_id": "999af35c-4061-4ece-8581-7d43fc988ba4", "title": "WG"',
            },
        }
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 1
    assert result[0]["toolUse"]["toolUseId"] == "tooluse_MAh2QLVjBRkvi5QJkLQ08V"
    assert result[0]["toolUse"]["input"] == {}


def test_bedrock_tool_call_invoke_unconvertible_raises_non_retryable_bad_request():
    """
    Conversion failures are client input errors, so they must surface as a non-retryable
    BadRequestError instead of a bare Exception that maps to APIConnectionError, and the
    message must not embed the tool call payload (issue #35303).
    """
    tool_calls = [{"id": "call_bad", "type": "function", "function": None}]

    with pytest.raises(litellm.BadRequestError) as exc_info:
        _convert_to_bedrock_tool_call_invoke(tool_calls)

    assert exc_info.value.status_code == 400
    assert "call_bad" in str(exc_info.value)
    assert "function" not in str(exc_info.value).split("Received error=")[0]


def test_make_valid_bedrock_tool_name_preserves_hyphens():
    assert make_valid_bedrock_tool_name("my-tool") == "my-tool"
    assert (
        make_valid_bedrock_tool_name("CreateCaseKnowledgeArticle_foTWsqR6yDt-OnSsvR5e6Q")
        == "CreateCaseKnowledgeArticle_foTWsqR6yDt-OnSsvR5e6Q"
    )


def test_bedrock_tool_name_sanitized_consistently_in_tools_and_tool_use():
    """toolSpec and toolUse names must match after sanitization (issue #5007)."""
    raw_name = "foo@bar"
    tools = [
        {
            "type": "function",
            "function": {
                "name": raw_name,
                "description": "test",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    tool_spec_name = _bedrock_tools_pt(tools)[0]["toolSpec"]["name"]

    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": raw_name, "arguments": "{}"},
        }
    ]
    tool_use_name = _convert_to_bedrock_tool_call_invoke(tool_calls)[0]["toolUse"]["name"]

    assert tool_spec_name == "foo_bar"
    assert tool_use_name == tool_spec_name


def test_bedrock_converse_messages_pt_tool_use_matches_tool_spec_hyphen_name():
    """Hyphenated tool names are preserved and consistent in multi-turn history."""
    tool_name = "my-tool"
    messages = [
        {"role": "user", "content": "call the tool"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_hyphen",
                    "type": "function",
                    "function": {"name": tool_name, "arguments": "{}"},
                }
            ],
        },
    ]
    translated = _bedrock_converse_messages_pt(messages=messages, model="", llm_provider="")
    tool_use_blocks = [block for msg in translated for block in msg.get("content", []) if "toolUse" in block]
    assert len(tool_use_blocks) == 1
    assert tool_use_blocks[0]["toolUse"]["name"] == tool_name

    tool_spec_name = _bedrock_tools_pt(
        [
            {
                "type": "function",
                "function": {
                    "name": tool_name,
                    "description": "test",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]
    )[0]["toolSpec"]["name"]
    assert tool_spec_name == tool_name


def test_bedrock_tool_call_invoke_multiple_normal_tools():
    """Multiple separate tool calls (normal parallel calling) work correctly."""
    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "NYC"}',
            },
        },
        {
            "id": "call_2",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city": "LA"}',
            },
        },
    ]
    result = _convert_to_bedrock_tool_call_invoke(tool_calls)
    assert len(result) == 2
    assert result[0]["toolUse"]["toolUseId"] == "call_1"
    assert result[1]["toolUse"]["toolUseId"] == "call_2"


# ========================================================================
# Tool result deduplication tests (Case D in sanitize_messages_for_tool_calling)
# ========================================================================


def test_sanitize_messages_deduplicates_tool_results():
    """
    Anthropic requires exactly one tool_result per tool_use. When conversation
    history (e.g. from session resume) contains duplicate tool result messages
    with the same tool_call_id, sanitize_messages_for_tool_calling should keep
    only the last occurrence.

    Without this fix, Anthropic rejects with:
        each tool_use must have a single result. Found multiple tool_result
        blocks with id: <id>
    """
    original = litellm.modify_params
    litellm.modify_params = True
    try:
        messages = [
            {"role": "user", "content": "What's the weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_abc123",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    }
                ],
            },
            # First tool result (stale/duplicate)
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "content": "Partial result...",
            },
            # Second tool result (final/complete — should be kept)
            {
                "role": "tool",
                "tool_call_id": "call_abc123",
                "content": '{"temperature": 72, "condition": "sunny"}',
            },
        ]

        result = sanitize_messages_for_tool_calling(messages)

        # Count tool messages with this ID — should be exactly 1
        tool_results = [m for m in result if m.get("role") == "tool" and m.get("tool_call_id") == "call_abc123"]
        assert len(tool_results) == 1
        # Should keep the LAST occurrence (most complete)
        assert tool_results[0]["content"] == '{"temperature": 72, "condition": "sunny"}'
    finally:
        litellm.modify_params = original


def test_sanitize_messages_preserves_unique_tool_results():
    """
    When each tool_call_id has exactly one tool_result, no deduplication should
    occur. Messages should pass through unchanged.
    """
    original = litellm.modify_params
    litellm.modify_params = True
    try:
        messages = [
            {"role": "user", "content": "Get weather for two cities"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "NYC"}',
                        },
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "LA"}',
                        },
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "72F"},
            {"role": "tool", "tool_call_id": "call_2", "content": "85F"},
        ]

        result = sanitize_messages_for_tool_calling(messages)

        tool_results = [m for m in result if m.get("role") == "tool"]
        assert len(tool_results) == 2
        assert tool_results[0]["tool_call_id"] == "call_1"
        assert tool_results[0]["content"] == "72F"
        assert tool_results[1]["tool_call_id"] == "call_2"
        assert tool_results[1]["content"] == "85F"
    finally:
        litellm.modify_params = original


def test_sanitize_messages_dedup_disabled_when_modify_params_false():
    """
    When litellm.modify_params is False, messages should be returned as-is
    even if they contain duplicate tool results.
    """
    original = litellm.modify_params
    litellm.modify_params = False
    try:
        messages = [
            {"role": "user", "content": "Test"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_dup",
                        "type": "function",
                        "function": {"name": "test", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_dup", "content": "first"},
            {"role": "tool", "tool_call_id": "call_dup", "content": "second"},
        ]

        result = sanitize_messages_for_tool_calling(messages)

        # Should be unchanged — no sanitization when modify_params=False
        assert result == messages
    finally:
        litellm.modify_params = original


def test_sanitize_messages_dedup_scoped_per_turn_preserves_cross_turn():
    """
    When the same tool_call_id appears in two different assistant turns
    (separated by a user message), both tool results must be preserved.
    Deduplication should only apply within a single contiguous tool-result
    block, not globally across the conversation.

    Without per-turn scoping this would incorrectly drop the first tool result,
    leaving the first assistant message without its required result (which
    Anthropic would reject).
    """
    original = litellm.modify_params
    litellm.modify_params = True
    try:
        messages = [
            {"role": "user", "content": "First question"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_X",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q": "a"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_X", "content": "result_turn_1"},
            {"role": "user", "content": "Second question"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_X",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": '{"q": "b"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_X", "content": "result_turn_2"},
        ]

        result = sanitize_messages_for_tool_calling(messages)

        # Both tool results must survive — one per turn
        tool_results = [m for m in result if m.get("role") == "tool" and m.get("tool_call_id") == "call_X"]
        assert len(tool_results) == 2, (
            f"Expected 2 tool results (one per turn), got {len(tool_results)}. "
            "Dedup may be global instead of per-turn scoped."
        )
        assert tool_results[0]["content"] == "result_turn_1"
        assert tool_results[1]["content"] == "result_turn_2"
    finally:
        litellm.modify_params = original


def test_sanitize_messages_combined_case_a_and_case_d():
    """
    Combined Case A + Case D: an assistant message has two tool_calls —
    one with a missing result (Case A should inject a dummy) and one with
    duplicate results (Case D should deduplicate to keep only the last).

    This validates that both sanitization passes compose correctly without
    interfering with each other.
    """
    original = litellm.modify_params
    litellm.modify_params = True
    try:
        messages = [
            {"role": "user", "content": "Do two things"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_missing",
                        "type": "function",
                        "function": {"name": "tool_a", "arguments": "{}"},
                    },
                    {
                        "id": "call_duped",
                        "type": "function",
                        "function": {"name": "tool_b", "arguments": '{"q": "x"}'},
                    },
                ],
            },
            # No result for call_missing — Case A should inject a dummy
            # Duplicate results for call_duped — Case D should keep last
            {"role": "tool", "tool_call_id": "call_duped", "content": "stale_result"},
            {"role": "tool", "tool_call_id": "call_duped", "content": "fresh_result"},
            {"role": "user", "content": "Now summarize"},
        ]

        result = sanitize_messages_for_tool_calling(messages)

        # Collect tool results from the output
        tool_results = [m for m in result if m.get("role") in ("tool", "function")]

        # Case A: call_missing should have a dummy result injected
        missing_results = [m for m in tool_results if m.get("tool_call_id") == "call_missing"]
        assert len(missing_results) == 1, (
            f"Expected 1 dummy result for call_missing (Case A), got {len(missing_results)}"
        )

        # Case D: call_duped should have exactly 1 result (the fresh one)
        duped_results = [m for m in tool_results if m.get("tool_call_id") == "call_duped"]
        assert len(duped_results) == 1, (
            f"Expected 1 result for call_duped after dedup (Case D), got {len(duped_results)}"
        )
        assert duped_results[0]["content"] == "fresh_result", (
            f"Expected last-wins 'fresh_result', got '{duped_results[0]['content']}'"
        )

        # Verify tool results immediately follow the assistant message
        asst_idx = next(i for i, m in enumerate(result) if m.get("role") == "assistant")
        tool_msgs_after_asst = [m for m in result[asst_idx + 1 :] if m.get("role") in ("tool", "function")]
        assert len(tool_msgs_after_asst) == 2, (
            f"Expected 2 tool results after assistant, got {len(tool_msgs_after_asst)}"
        )
        # Both tool_call_ids should be present (order may vary)
        tool_ids = {m["tool_call_id"] for m in tool_msgs_after_asst}
        assert tool_ids == {
            "call_missing",
            "call_duped",
        }, f"Expected tool_call_ids {{call_missing, call_duped}}, got {tool_ids}"
    finally:
        litellm.modify_params = original


def test_sanitize_messages_drops_tool_results_the_latest_assistant_turn_did_not_ask_for(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "modify_params", True)
    weather_call: Final = {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
    time_call: Final = ChatCompletionMessageToolCall(
        id="call_b", type="function", function=Function(name="get_time", arguments="{}")
    )
    weather_answer: Final = {"role": "tool", "tool_call_id": "call_a", "content": "18C"}
    time_answer: Final = {"role": "tool", "tool_call_id": "call_b", "content": "noon"}
    asked_for_time: Final = {"role": "assistant", "content": None, "tool_calls": [time_call]}
    done: Final = {"role": "assistant", "content": "Done"}
    messages: Final = (
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": None, "tool_calls": [weather_call]},
        weather_answer,
        {"role": "user", "content": "Time?"},
        asked_for_time,
        time_answer,
        weather_answer,
        done,
        time_answer,
    )

    sanitized: Final = sanitize_messages_for_tool_calling(list(messages))

    assert tuple(sanitized) == (*messages[:6], done)


def _sanitize_seconds(answers: int) -> float:
    tool_calls: Final = [
        {"id": f"call_{index}", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
        for index in range(answers)
    ]
    messages: Final = (
        {"role": "user", "content": "Weather everywhere?"},
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
        *({"role": "tool", "tool_call_id": f"call_{index}", "content": "18C"} for index in range(answers)),
        {"role": "user", "content": "And now?"},
    )

    def once() -> float:
        started: Final = time.perf_counter()
        sanitized: Final = sanitize_messages_for_tool_calling(list(messages))
        elapsed: Final = time.perf_counter() - started
        assert tuple(sanitized) == messages
        return elapsed

    return min(once() for _ in range(3))


def test_sanitize_messages_cost_grows_linearly_with_the_number_of_answered_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(litellm, "modify_params", True)

    growth: Final = _sanitize_seconds(4000) / _sanitize_seconds(1000)

    assert growth < 11.0, f"cost grew {growth:.1f}x for 4x the tool answers"


def test_anthropic_messages_pt_file_block_preserves_cache_control():
    """
    Test that cache_control is preserved on file-type content blocks
    when translated to Anthropic document params.
    Regression test for https://github.com/BerriAI/litellm/issues/23873
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "file",
                    "file": {
                        "filename": "doc.pdf",
                        "file_data": "data:application/pdf;base64,JVBERi0xLjQ=",
                    },
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": "Summarize this document.",
                    "cache_control": {"type": "ephemeral"},
                },
            ],
        }
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-20250514", llm_provider="anthropic")

    content_blocks = result[0]["content"]
    assert len(content_blocks) == 2

    # Document block (from file) should preserve cache_control
    doc_block = content_blocks[0]
    assert doc_block["type"] == "document"
    assert "cache_control" in doc_block, "cache_control was dropped from file/document block"
    assert doc_block["cache_control"]["type"] == "ephemeral"

    # Text block should also preserve cache_control
    text_block = content_blocks[1]
    assert text_block["type"] == "text"
    assert "cache_control" in text_block
    assert text_block["cache_control"]["type"] == "ephemeral"


def test_add_cache_point_tool_block_passes_ttl_for_claude_4_5(monkeypatch):
    """
    Tools with cache_control ttl should preserve the ttl in the cachePoint
    block for Claude 4.5+ models on Bedrock, matching the behavior of system
    block cache_control.

    Without this fix, tool cachePoint is always {"type": "default"} (5m),
    while system blocks can have ttl="1h", violating Bedrock's non-increasing
    TTL ordering constraint (tools -> system -> messages).

    Ref: https://github.com/BerriAI/litellm/issues/XXXXX

    Forces the bundled local cost map so ttl eligibility (driven by
    `cache_creation_input_token_cost_above_1hr` in litellm.model_cost) reads
    this branch's pricing data rather than the network-fetched `main` copy,
    which lacks the fix until merge.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        add_cache_point_tool_block,
    )

    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        tool_with_1h = {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
            "cache_control": {"type": "ephemeral", "ttl": "1h"},
        }

        # Claude 4.5 model: ttl should be preserved
        result = add_cache_point_tool_block(tool_with_1h, model="jp.anthropic.claude-opus-4-7")
        assert result is not None
        assert result["cachePoint"]["type"] == "default"
        assert result["cachePoint"]["ttl"] == "1h"

        # Claude 4.5 model with 5m ttl: also preserved
        tool_with_5m = {
            "cache_control": {"type": "ephemeral", "ttl": "5m"},
        }
        result_5m = add_cache_point_tool_block(tool_with_5m, model="jp.anthropic.claude-opus-4-7")
        assert result_5m is not None
        assert result_5m["cachePoint"]["ttl"] == "5m"

        # Older model: ttl should be stripped
        result_old = add_cache_point_tool_block(tool_with_1h, model="anthropic.claude-3-5-sonnet-20241022-v2:0")
        assert result_old is not None
        assert result_old["cachePoint"]["type"] == "default"
        assert "ttl" not in result_old["cachePoint"]

        # No model provided: ttl should be stripped (safe default)
        result_no_model = add_cache_point_tool_block(tool_with_1h, model=None)
        assert result_no_model is not None
        assert "ttl" not in result_no_model["cachePoint"]

        # No cache_control: returns None (unchanged behavior)
        tool_no_cache = {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {"type": "object"}},
        }
        assert add_cache_point_tool_block(tool_no_cache) is None

        # cache_control without ttl: returns default cachePoint (unchanged behavior)
        tool_no_ttl = {"cache_control": {"type": "ephemeral"}}
        result_no_ttl = add_cache_point_tool_block(tool_no_ttl, model="us.anthropic.claude-sonnet-4-5-20250929-v1:0")
        assert result_no_ttl is not None
        assert result_no_ttl["cachePoint"]["type"] == "default"
        assert "ttl" not in result_no_ttl["cachePoint"]
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_add_cache_point_tool_block_stands_down_for_model_without_prompt_caching(monkeypatch):
    """A tool carrying cache_control must not become a cachePoint for a Bedrock model
    whose cost-map entry lacks prompt caching support, since Bedrock rejects the whole
    request. An unmapped id keeps emitting so ARN deployments do not lose caching."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        add_cache_point_tool_block,
    )

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    tool = {"cache_control": {"type": "ephemeral"}}

    assert add_cache_point_tool_block(tool, model="nvidia.nemotron-super-3-120b") is None
    assert add_cache_point_tool_block(tool, model="us.nvidia.nemotron-super-3-120b") is None
    assert add_cache_point_tool_block(
        tool, model="arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/abc123"
    ) == {"cachePoint": {"type": "default"}}
    assert add_cache_point_tool_block(tool, model="us.anthropic.claude-sonnet-4-5-20250929-v1:0") == {
        "cachePoint": {"type": "default"}
    }


def test_bedrock_tools_pt_passes_ttl_for_claude_4_5(monkeypatch):
    """
    End-to-end: _bedrock_tools_pt should produce cachePoint blocks with ttl
    for Claude 4.5+ models when tools have cache_control with ttl.

    Forces the bundled local cost map so ttl eligibility (driven by
    `cache_creation_input_token_cost_above_1hr` in litellm.model_cost) reads
    this branch's pricing data rather than the network-fetched `main` copy,
    which lacks the fix until merge.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import _bedrock_tools_pt

    old_env = os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP")
    old_cost = litellm.model_cost
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    litellm.model_cost = litellm.get_model_cost_map(url="")
    try:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
                "cache_control": {"type": "ephemeral", "ttl": "1h"},
            }
        ]

        # Claude 4.5: cachePoint should have ttl
        result = _bedrock_tools_pt(tools, model="jp.anthropic.claude-opus-4-7")
        cache_blocks = [b for b in result if "cachePoint" in b]
        assert len(cache_blocks) == 1
        assert cache_blocks[0]["cachePoint"]["ttl"] == "1h"

        # Older model: cachePoint should not have ttl
        result_old = _bedrock_tools_pt(tools, model="anthropic.claude-3-5-sonnet-20241022-v2:0")
        cache_blocks_old = [b for b in result_old if "cachePoint" in b]
        assert len(cache_blocks_old) == 1
        assert "ttl" not in cache_blocks_old[0]["cachePoint"]
    finally:
        litellm.model_cost = old_cost
        if old_env is None:
            os.environ.pop("LITELLM_LOCAL_MODEL_COST_MAP", None)
        else:
            monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", old_env)


def test_convert_to_anthropic_tool_result_openai_file_pdf_becomes_document():
    """
    OpenAI `{type: "file", file: {file_data: "data:application/pdf;..."}}` inside
    a tool-message content list should translate to an Anthropic document block
    inside the tool_result content. Reuses anthropic_process_openai_file_message,
    which already handles this for user messages.
    """
    pdf_b64 = "JVBERi0xLjQKJeLjz9MK"
    message = {
        "tool_call_id": "toolu_pdf_1",
        "role": "tool",
        "name": "fetch_document",
        "content": [
            {
                "type": "file",
                "file": {
                    "file_data": f"data:application/pdf;base64,{pdf_b64}",
                    "filename": "summary.pdf",
                },
            },
        ],
    }

    result = _convert_to_bedrock_tool_call_result(message)

    tool_result = result["toolResult"]
    assert len(tool_result["content"]) == 1
    assert "document" in tool_result["content"][0]
    assert tool_result["content"][0]["document"]["format"] == "pdf"
    assert tool_result["content"][0]["document"]["source"]["bytes"] == pdf_b64


def test_convert_to_bedrock_tool_call_result_maps_tool_references_to_text() -> None:
    tool_reference_message: Final[ChatCompletionToolMessage] = {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": [
            {"type": "tool_reference", "tool_name": "WebFetch"},
            {"type": "tool_reference", "tool_name": "WebSearch"},
        ],
    }
    mixed_message: Final[ChatCompletionToolMessage] = {
        "role": "tool",
        "tool_call_id": "toolu_2",
        "content": [
            {"type": "text", "text": "Loaded tools:"},
            {"type": "tool_reference", "tool_name": "WebSearch"},
        ],
    }

    tool_reference_result: Final = _convert_to_bedrock_tool_call_result(tool_reference_message)
    mixed_result: Final = _convert_to_bedrock_tool_call_result(mixed_message)

    assert tool_reference_result == {
        "toolResult": {
            "toolUseId": "toolu_1",
            "content": [{"text": "WebFetch"}, {"text": "WebSearch"}],
        }
    }
    assert mixed_result == {
        "toolResult": {
            "toolUseId": "toolu_2",
            "content": [{"text": "Loaded tools:"}, {"text": "WebSearch"}],
        }
    }


def test_bedrock_converse_messages_pt_document_various_formats():
    """Test that various document media types produce the correct format value."""
    test_cases = [
        ("application/pdf", "pdf"),
        ("text/csv", "csv"),
        ("text/html", "html"),
        ("text/plain", "txt"),
        ("text/markdown", "md"),
        (
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "docx",
        ),
    ]

    for media_type, expected_format in test_cases:
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": "dGVzdA==",
                        },
                    },
                ],
            }
        ]

        result = _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")

        doc_block = result[0]["content"][0]
        assert doc_block["document"]["format"] == expected_format, (
            f"Expected format '{expected_format}' for media_type '{media_type}', "
            f"got '{doc_block['document']['format']}'"
        )


def test_bedrock_converse_messages_pt_document_deterministic_name():
    """Test that the same document data always produces the same name."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "dGVzdA==",
                    },
                },
            ],
        }
    ]

    result1 = _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")
    result2 = _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")

    name1 = result1[0]["content"][0]["document"]["name"]
    name2 = result2[0]["content"][0]["document"]["name"]
    assert name1 == name2


def test_bedrock_converse_messages_pt_renames_duplicate_document_names():
    """
    The same document in multiple turns must not produce duplicate names;
    Bedrock rejects requests with "Messages can not contain duplicate
    document names". The first occurrence keeps its hash-based name and
    later occurrences get a deterministic positional suffix.
    """
    document_block = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": "dGVzdA==",
        },
    }
    messages = [
        {
            "role": "user",
            "content": [document_block, {"type": "text", "text": "summarize this"}],
        },
        {"role": "assistant", "content": "It says test."},
        {
            "role": "user",
            "content": [document_block, {"type": "text", "text": "summarize again"}],
        },
    ]

    result1 = _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")
    result2 = _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")

    names1 = [block["document"]["name"] for message in result1 for block in message["content"] if "document" in block]
    names2 = [block["document"]["name"] for message in result2 for block in message["content"] if "document" in block]

    assert len(names1) == 2
    assert len(set(names1)) == 2
    assert names1[1] == f"{names1[0]}_2"
    assert names1 == names2

    single_turn = _bedrock_converse_messages_pt([messages[0]], "anthropic.claude-sonnet-4-6", "bedrock")
    assert names1[0] == single_turn[0]["content"][0]["document"]["name"]


def test_rename_duplicate_bedrock_document_names_skips_organic_suffixes():
    """
    A renamed duplicate must not collide with a document whose organic name
    already carries the would-be suffix (e.g. an existing ``report_2``),
    regardless of whether that document appears before or after the rename.
    """

    def _contents(names):
        return [
            {
                "role": "user",
                "content": [{"document": {"name": name}} for name in names],
            }
        ]

    def _names(contents):
        return [block["document"]["name"] for block in contents[0]["content"]]

    organic_first = _rename_duplicate_bedrock_document_names(_contents(["report", "report_2", "report"]))
    assert _names(organic_first) == ["report", "report_2", "report_3"]

    organic_last = _rename_duplicate_bedrock_document_names(_contents(["report", "report", "report_2"]))
    assert _names(organic_last) == ["report", "report_3", "report_2"]


def test_bedrock_converse_messages_pt_document_rejects_url_source():
    """Test that a URL-type document source raises a clear error instead of KeyError."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "url",
                        "url": "https://example.com/doc.pdf",
                    },
                },
            ],
        }
    ]

    with pytest.raises(ValueError, match="only supports base64-encoded"):
        _bedrock_converse_messages_pt(messages, "anthropic.claude-sonnet-4-6", "bedrock")


def _collect_cache_points(blocks):
    return [block["cachePoint"] for message in blocks for block in message["content"] if "cachePoint" in block]


@pytest.mark.parametrize(
    "messages",
    [
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "conversation history",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
        ],
        [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": "assistant reply",
                        "cache_control": {"type": "ephemeral", "ttl": "1h"},
                    }
                ],
            },
        ],
    ],
)
def test_bedrock_converse_message_level_cache_point_preserves_ttl(messages):
    """
    Regression for https://github.com/BerriAI/litellm/issues/32154: message-level
    cache_control ttl was silently dropped because the message-level
    _get_cache_point_block call sites never passed model=, so multi-turn prefixes
    fell back to the 5m default while the system prompt kept 1h, churning the
    cache every turn on models like Opus 4.8.
    """
    result = _bedrock_converse_messages_pt(
        messages=messages,
        model="eu.anthropic.claude-opus-4-8",
        llm_provider="bedrock",
    )

    cache_points = _collect_cache_points(result)
    assert cache_points == [{"type": "default", "ttl": "1h"}]


@pytest.mark.asyncio
async def test_bedrock_converse_message_level_cache_point_preserves_ttl_async():
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "conversation history",
                    "cache_control": {"type": "ephemeral", "ttl": "1h"},
                }
            ],
        },
    ]

    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="eu.anthropic.claude-opus-4-8",
        llm_provider="bedrock",
    )

    assert _collect_cache_points(result) == [{"type": "default", "ttl": "1h"}]


def _n_choices_response(*names_per_choice):
    from types import SimpleNamespace

    choices = [
        SimpleNamespace(
            message=SimpleNamespace(
                tool_calls=[SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments="{}"))]
            )
        )
        for i, name in enumerate(names_per_choice)
    ]
    return SimpleNamespace(choices=choices)


def test_get_tool_calls_from_response_defaults_to_primary_choice_only():
    from litellm.litellm_core_utils.prompt_templates.factory import get_tool_calls_from_response

    response = _n_choices_response("tool_alpha", "tool_beta")

    assert [tc["name"] for tc in get_tool_calls_from_response(response)] == ["tool_alpha"]


def test_get_tool_calls_from_response_include_all_choices_reads_every_choice():
    from litellm.litellm_core_utils.prompt_templates.factory import get_tool_calls_from_response

    response = _n_choices_response("tool_alpha", "tool_beta")

    names = [tc["name"] for tc in get_tool_calls_from_response(response, include_all_choices=True)]
    assert names == ["tool_alpha", "tool_beta"]


def test_get_tool_calls_from_response_silences_redacted_arguments(caplog):
    from litellm.litellm_core_utils.prompt_templates.factory import (
        get_tool_calls_from_response,
    )

    response: Final = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "Read",
                                "arguments": "redacted-by-litellm",
                            },
                        }
                    ]
                }
            }
        ]
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [{"id": "call_1", "name": "Read", "arguments": {}}]
    assert "Failed to parse tool call arguments" not in caplog.text


def test_get_tool_calls_from_response_warns_for_malformed_arguments(caplog):
    from litellm.litellm_core_utils.prompt_templates.factory import (
        get_tool_calls_from_response,
    )

    response: Final = {
        "choices": [
            {
                "message": {
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "Read",
                                "arguments": "not-json",
                            },
                        }
                    ]
                }
            }
        ]
    }

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [{"id": "call_1", "name": "Read", "arguments": {}}]
    assert "Failed to parse tool call arguments" in caplog.text


def _concatenated_json(*payloads: dict[str, object]) -> str:
    return "".join(json.dumps(payload, separators=(",", ":")) for payload in payloads)


def _function_tool_call(call_id: str | None, name: str, arguments: str) -> dict[str, object]:
    return {"id": call_id, "function": {"name": name, "arguments": arguments}}


def _chat_tool_response(*tool_calls: dict[str, object]) -> dict[str, object]:
    return {"choices": [{"message": {"tool_calls": list(tool_calls)}}]}


def test_get_tool_calls_from_response_expands_distinct_concatenated_arguments(caplog):
    raw = '{"flag":true}{"box":"A","limit":50}'
    response: Final = _chat_tool_response(_function_tool_call("call_move", "move", raw))

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [
        {"id": "call_move", "name": "move", "arguments": {"flag": True}},
        {"id": "call_move__concat_1", "name": "move", "arguments": {"box": "A", "limit": 50}},
    ]
    assert "Recovered 2 tool call(s)" in caplog.text
    assert "move" in caplog.text
    assert "flag" not in caplog.text


def test_get_tool_calls_from_response_expands_responses_api_concatenated_arguments():
    response: Final = {
        "output": [
            {
                "type": "function_call",
                "call_id": "call_move",
                "name": "move",
                "arguments": '{"flag":true}{"box":"A","limit":50}',
            }
        ]
    }

    assert get_tool_calls_from_response(response) == [
        {"id": "call_move", "name": "move", "arguments": {"flag": True}},
        {"id": "call_move__concat_1", "name": "move", "arguments": {"box": "A", "limit": 50}},
    ]


def test_get_tool_calls_from_response_collapses_identical_concatenated_arguments():
    response: Final = _chat_tool_response(_function_tool_call("call_move", "move", '{"flag":true}' * 3))

    assert get_tool_calls_from_response(response) == [
        {"id": "call_move", "name": "move", "arguments": {"flag": True}},
    ]


def test_get_tool_calls_from_response_does_not_expand_a_valid_json_array():
    response: Final = _chat_tool_response(_function_tool_call("call_batch", "batch", '[{"a":1},{"b":2}]'))

    assert get_tool_calls_from_response(response) == [
        {"id": "call_batch", "name": "batch", "arguments": {}},
    ]


@pytest.mark.parametrize("arguments", ('{"a":1}{"b":', '0{"x":1}'))
def test_get_tool_calls_from_response_drops_partial_concatenated_arguments(arguments: str, caplog):
    response: Final = _chat_tool_response(_function_tool_call("call_move", "move", arguments))

    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        tool_calls: Final = get_tool_calls_from_response(response)

    assert tool_calls == [{"id": "call_move", "name": "move", "arguments": {}}]
    assert "Failed to parse tool call arguments" in caplog.text


@pytest.mark.parametrize(("count", "expands"), ((8, True), (9, False)))
def test_get_tool_calls_from_response_caps_distinct_concatenated_arguments(count: int, expands: bool):
    raw = _concatenated_json(*({"n": index} for index in range(count)))
    response: Final = _chat_tool_response(_function_tool_call("call", "move", raw))

    tool_calls: Final = get_tool_calls_from_response(response)

    if expands:
        assert [call["id"] for call in tool_calls] == ["call", *(f"call__concat_{index}" for index in range(1, count))]
        assert [call["arguments"] for call in tool_calls] == [{"n": index} for index in range(count)]
        return
    assert tool_calls == [{"id": "call", "name": "move", "arguments": {}}]


def test_get_tool_calls_from_response_skips_concat_ids_taken_by_a_sibling():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = _chat_tool_response(
        _function_tool_call("call", "move", raw),
        _function_tool_call("call__concat_1", "look", '{"x":1}'),
    )

    assert [call["id"] for call in get_tool_calls_from_response(response)] == [
        "call",
        "call__concat_2",
        "call__concat_1",
    ]


def test_get_tool_calls_from_response_keeps_sanitized_concat_ids_distinct():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = _chat_tool_response(
        _function_tool_call("a:b", "move", raw),
        _function_tool_call("a_b__concat_1", "look", '{"x":1}'),
    )

    ids: Final = [call["id"] for call in get_tool_calls_from_response(response)]
    sanitized: Final = [sanitize_anthropic_tool_use_id(call_id) for call_id in ids if isinstance(call_id, str)]

    assert len(sanitized) == len(set(sanitized))
    assert ids == ["a:b", "a:b__concat_2", "a_b__concat_1"]


def test_get_tool_calls_from_response_bumps_suffix_when_sibling_sanitizes_onto_it():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = _chat_tool_response(
        _function_tool_call("a_b", "move", raw),
        _function_tool_call("a:b__concat_1", "look", '{"x":1}'),
    )

    ids: Final = [call["id"] for call in get_tool_calls_from_response(response)]
    sanitized: Final = [sanitize_anthropic_tool_use_id(call_id) for call_id in ids if isinstance(call_id, str)]

    assert len(ids) == len(sanitized)
    assert len(sanitized) == len(set(sanitized))
    assert ids == ["a_b", "a_b__concat_2", "a:b__concat_1"]


def test_get_tool_calls_from_response_continues_concat_suffixes_per_sanitized_base():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = _chat_tool_response(
        _function_tool_call("x", "move", raw),
        _function_tool_call("x", "move", raw),
    )

    assert [call["id"] for call in get_tool_calls_from_response(response)] == [
        "x",
        "x__concat_1",
        "x",
        "x__concat_2",
    ]


def test_get_tool_calls_from_response_skips_a_run_of_reserved_concat_ids():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    siblings: Final = tuple(_function_tool_call(f"call__concat_{index}", "look", '{"x":1}') for index in range(1, 51))
    response: Final = _chat_tool_response(_function_tool_call("call", "move", raw), *siblings)

    ids: Final = [call["id"] for call in get_tool_calls_from_response(response)]

    assert ids[0] == "call"
    assert ids[1] == "call__concat_51"


def test_get_tool_calls_from_response_reserves_concat_ids_across_choices():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = {
        "choices": [
            {"message": {"tool_calls": [_function_tool_call("call", "move", raw)]}},
            {"message": {"tool_calls": [_function_tool_call("call__concat_1", "look", '{"x":1}')]}},
        ]
    }

    assert [call["id"] for call in get_tool_calls_from_response(response, include_all_choices=True)] == [
        "call",
        "call__concat_2",
        "call__concat_1",
    ]


def test_get_tool_calls_from_response_does_not_invent_ids_for_a_missing_call_id():
    raw = _concatenated_json({"a": 1}, {"b": 2})
    response: Final = _chat_tool_response(_function_tool_call(None, "move", raw))

    tool_calls: Final = get_tool_calls_from_response(response)

    assert len(tool_calls) == 2
    assert all(call["id"] is None for call in tool_calls)
    assert [call["arguments"] for call in tool_calls] == [{"a": 1}, {"b": 2}]


def test_group_tool_exchanges_pairs_assistant_with_its_tool_rows():
    from litellm.litellm_core_utils.prompt_templates.factory import group_tool_exchanges

    messages = [
        {"role": "user", "content": "first turn"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tu_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}},
                {"id": "tu_2", "type": "function", "function": {"name": "Grep", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "tu_1", "content": "file body"},
        {"role": "tool", "tool_call_id": "tu_2", "content": "matches"},
        {"role": "user", "content": "live instruction"},
    ]

    assert group_tool_exchanges(messages) == ((0,), (1, 2, 3), (4,))


def test_group_tool_exchanges_uses_ownership_not_adjacency():
    """A tool row answering some other call must not be swept into the exchange
    it happens to sit next to."""
    from litellm.litellm_core_utils.prompt_templates.factory import group_tool_exchanges

    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "Read", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "unrelated", "content": "not an answer to tu_1"},
        {"role": "tool", "tool_call_id": "tu_1", "content": "file body"},
    ]

    assert group_tool_exchanges(messages) == ((0,), (1,), (2,))


def test_group_tool_exchanges_assistant_without_tool_calls_stands_alone():
    from litellm.litellm_core_utils.prompt_templates.factory import group_tool_exchanges

    messages = [
        {"role": "assistant", "content": "no tools here"},
        {"role": "user", "content": "next"},
    ]

    assert group_tool_exchanges(messages) == ((0,), (1,))
    assert group_tool_exchanges([]) == ()


def test_group_tool_exchanges_is_linear_in_message_count():
    """Grouping runs on every guardrail write-back, over a message array the
    caller controls, so it has to stay linear. Accumulating groups by rebuilding
    a tuple each iteration made this O(n^2): 20k standalone messages took 312ms
    and 100k would take minutes. Linear finishes in single-digit ms, so this
    ceiling has ~200x headroom while a quadratic rewrite blows straight past it.
    """
    import time

    from litellm.litellm_core_utils.prompt_templates.factory import group_tool_exchanges

    messages = [{"role": "user", "content": "x"} for _ in range(100_000)]

    started = time.perf_counter()
    groups = group_tool_exchanges(messages)
    elapsed = time.perf_counter() - started

    assert len(groups) == 100_000
    assert elapsed < 3.0, f"grouping 100k messages took {elapsed:.2f}s; suspect superlinear accumulation"


_PDF_DATA_URI = "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.4 regression fixture").decode()
_PNG_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def _text_blocks(message):
    return [block["text"] for block in message["content"] if "text" in block]


def test_bedrock_converse_pdf_only_user_message_gets_text_block():
    """
    Regression for LIT-4523: Claude Code sends a PDF as a user turn whose only
    content is the document (an image_url part with a pdf data URI after the
    /v1/messages -> completion bridge). Bedrock Converse rejects any user
    message carrying a document without a sibling text block, so the builder
    must inject a placeholder text block.
    """
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": _PDF_DATA_URI}}],
        }
    ]

    result = _bedrock_converse_messages_pt(messages, "anthropic.claude-haiku-4-5", "bedrock")

    assert len(result) == 1
    assert any("document" in block for block in result[0]["content"])
    assert _text_blocks(result[0]) == [BEDROCK_DOCUMENT_PLACEHOLDER_TEXT]


def test_bedrock_converse_document_with_text_gets_no_extra_text_block():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _PDF_DATA_URI}},
                {"type": "text", "text": "summarize this"},
            ],
        }
    ]

    result = _bedrock_converse_messages_pt(messages, "anthropic.claude-haiku-4-5", "bedrock")

    assert _text_blocks(result[0]) == ["summarize this"]


def test_bedrock_converse_image_only_user_message_gets_no_text_block():
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": _PNG_DATA_URI}}],
        }
    ]

    result = _bedrock_converse_messages_pt(messages, "anthropic.claude-haiku-4-5", "bedrock")

    assert any("image" in block for block in result[0]["content"])
    assert _text_blocks(result[0]) == []


def test_bedrock_converse_tool_round_trip_document_injects_text_before_cache_point():
    """
    Claude Code shape: after a Read tool round trip, the document-only user
    turn (with cache_control) merges into the toolResult message. The injected
    text block must land before the trailing cachePoint so the cache boundary
    stays the final block, and earlier turns must stay untouched.
    """
    messages = [
        {"role": "user", "content": "read the pdf"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "tooluse_pdf1",
                    "type": "function",
                    "function": {"name": "Read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tooluse_pdf1", "content": "read ok"},
        {
            "role": "user",
            "content": [
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": "dGVzdA==",
                    },
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(messages, "anthropic.claude-haiku-4-5", "bedrock")

    assert _text_blocks(result[0]) == ["read the pdf"]
    document_message = result[-1]
    block_keys = [next(iter(block)) for block in document_message["content"]]
    assert block_keys == ["toolResult", "document", "text", "cachePoint"]
    assert _text_blocks(document_message) == [BEDROCK_DOCUMENT_PLACEHOLDER_TEXT]


@pytest.mark.asyncio
async def test_bedrock_converse_pdf_only_user_message_gets_text_block_async():
    messages = [
        {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": _PDF_DATA_URI}}],
        }
    ]

    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=messages,
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
    )

    assert len(result) == 1
    assert any("document" in block for block in result[0]["content"])
    assert _text_blocks(result[0]) == [BEDROCK_DOCUMENT_PLACEHOLDER_TEXT]


def test_convert_to_anthropic_tool_result_keeps_tool_reference_blocks():
    from litellm.litellm_core_utils.prompt_templates.factory import convert_to_anthropic_tool_result

    result = convert_to_anthropic_tool_result(
        {
            "role": "tool",
            "tool_call_id": "toolu_01",
            "content": [
                {"type": "text", "text": "loaded"},
                {"type": "tool_reference", "tool_name": "WebFetch"},
            ],
        }
    )

    assert result == {
        "type": "tool_result",
        "tool_use_id": "toolu_01",
        "content": [
            {"type": "text", "text": "loaded"},
            {"type": "tool_reference", "tool_name": "WebFetch"},
        ],
    }


def test_convert_gemini_tool_call_result_answers_tool_reference_only_result():
    """Every Gemini function call needs a function response, even when the tool result carries no text.
    Fixes: https://github.com/BerriAI/litellm/issues/37462
    """
    result = convert_to_gemini_tool_call_result(
        message=ChatCompletionToolMessage(
            role="tool",
            tool_call_id="toolu_01",
            content=[{"type": "tool_reference", "tool_name": "WebFetch"}],
        ),
        last_message_with_tool_calls={
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "toolu_01",
                    "type": "function",
                    "function": {"name": "ToolSearch", "arguments": '{"query": "select:WebFetch"}'},
                }
            ],
        },
    )

    assert result == {"function_response": {"name": "ToolSearch", "response": {"content": ""}}}


def test_convert_to_anthropic_tool_invoke_degrades_unpaired_server_tool_use():
    """A replayed srvtoolu_ call whose server tool result is not available
    (e.g. the Responses bridge replays items without provider_specific_fields)
    and that the client answered with its own tool message must become a plain
    client tool_use so the client's tool_result can pair with it. A dangling
    server_tool_use makes Anthropic 400 the request with
    "unexpected `tool_use_id` found in `tool_result` blocks"."""
    from litellm.litellm_core_utils.prompt_templates.factory import convert_to_anthropic_tool_invoke

    result = convert_to_anthropic_tool_invoke(
        tool_calls=[
            {
                "id": "srvtoolu_01Unpaired",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "zig version"}'},
            }
        ],
        web_search_results=None,
        tool_results=None,
        answered_tool_ids=frozenset({"srvtoolu_01Unpaired"}),
    )

    assert result == [
        {
            "type": "tool_use",
            "id": "srvtoolu_01Unpaired",
            "name": "web_search",
            "input": {"query": "zig version"},
        }
    ]


def test_convert_to_anthropic_tool_invoke_keeps_paired_server_tool_use():
    """When the paired server tool result is available, the srvtoolu_ call is
    still reconstructed as server_tool_use followed by its result block."""
    from litellm.litellm_core_utils.prompt_templates.factory import convert_to_anthropic_tool_invoke

    server_result = {
        "type": "web_search_tool_result",
        "tool_use_id": "srvtoolu_01Paired",
        "content": [{"type": "web_search_result", "url": "https://ziglang.org", "title": "Zig"}],
    }

    result = convert_to_anthropic_tool_invoke(
        tool_calls=[
            {
                "id": "srvtoolu_01Paired",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "zig version"}'},
            }
        ],
        web_search_results=[server_result],
        tool_results=None,
    )

    assert result == [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_01Paired",
            "name": "web_search",
            "input": {"query": "zig version"},
        },
        server_result,
    ]


def test_anthropic_messages_pt_keeps_system_role_after_user_turn():
    """Models flagged supports_mid_conversation_system accept role=system inside
    messages; the converter must emit it as a system message with its text
    blocks and cache_control intact instead of rejecting the role."""
    messages = [
        {"role": "user", "content": "First question"},
        {
            "role": "system",
            "content": [{"type": "text", "text": "Answer in one word.", "cache_control": {"type": "ephemeral"}}],
        },
        {"role": "assistant", "content": "Yes"},
        {"role": "user", "content": "Second question"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-opus-4-8", llm_provider="anthropic")

    assert [m["role"] for m in result] == ["user", "system", "assistant", "user"]
    assert result[1] == {
        "role": "system",
        "content": [{"type": "text", "text": "Answer in one word.", "cache_control": {"type": "ephemeral"}}],
    }


def test_anthropic_messages_pt_system_string_content_becomes_text_block():
    messages = [
        {"role": "user", "content": "First question"},
        {"role": "system", "content": "Answer in one word."},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-opus-4-8", llm_provider="anthropic")

    assert result[1] == {"role": "system", "content": [{"type": "text", "text": "Answer in one word."}]}


def test_anthropic_messages_pt_drops_a_system_message_with_no_text():
    """Anthropic rejects empty text blocks, so a text-less system message must
    vanish rather than reach the wire as an empty system turn."""
    messages = [
        {"role": "user", "content": "First question"},
        {"role": "system", "content": ""},
        {"role": "assistant", "content": "Yes"},
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-opus-4-8", llm_provider="anthropic")

    assert [m["role"] for m in result] == ["user", "assistant"]


@pytest.mark.parametrize(
    "assistant_message",
    (
        {
            "role": "assistant",
            "content": "4",
            "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "sig_abc123_looks_valid"}],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "sig_abc123_looks_valid"},
                {"type": "text", "text": "4"},
            ],
        },
    ),
    ids=("thinking_blocks", "inline_content"),
)
def test_anthropic_messages_pt_keeps_empty_but_signed_thinking_block(
    assistant_message: ChatCompletionAssistantMessage,
) -> None:
    """``display: omitted`` returns signed thinking blocks with empty text, and they
    must reach the next turn unchanged."""
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    result = anthropic_messages_pt(
        messages=[{"role": "user", "content": "What's 2+2?"}, assistant_message],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )

    assistant_msg = result[1]
    assert isinstance(assistant_msg["content"], list)
    assert assistant_msg["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig_abc123_looks_valid"}


def test_anthropic_messages_pt_keeps_non_empty_signed_thinking_block():
    """
    Regression: a real, non-empty, signed thinking block must still pass
    through unchanged.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What's 2+2?"},
        {
            "role": "assistant",
            "content": "4",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me add these numbers together.",
                    "signature": "sig_abc123_looks_valid",
                }
            ],
        },
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-5-20250929",
        llm_provider="anthropic",
    )

    assistant_msg = result[1]
    assert isinstance(assistant_msg["content"], list)
    thinking_block = next((b for b in assistant_msg["content"] if b.get("type") == "thinking"), None)
    assert thinking_block is not None, "non-empty signed thinking block must be kept"
    assert thinking_block["thinking"] == "Let me add these numbers together."
    assert thinking_block["signature"] == "sig_abc123_looks_valid"


def test_anthropic_messages_pt_keeps_redacted_thinking_block():
    """
    Regression: `redacted_thinking` blocks carry no signature and no plaintext
    `thinking` field by design, and must always be kept regardless of the new
    emptiness check (which only applies to `type == "thinking"` blocks).
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What's 2+2?"},
        {
            "role": "assistant",
            "content": "4",
            "thinking_blocks": [
                {
                    "type": "redacted_thinking",
                    "data": "encrypted_opaque_blob",
                }
            ],
        },
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-5-20250929",
        llm_provider="anthropic",
    )

    assistant_msg = result[1]
    assert isinstance(assistant_msg["content"], list)
    content_types = [block.get("type") for block in assistant_msg["content"]]
    assert "redacted_thinking" in content_types, "redacted_thinking blocks must always be kept"


def test_anthropic_messages_pt_drops_unsigned_thinking_block():
    """
    Regression (pre-existing behaviour): a thinking block with no signature
    (or an empty/null one) must still be dropped, independent of whether the
    thinking text is populated.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    messages = [
        {"role": "user", "content": "What's 2+2?"},
        {
            "role": "assistant",
            "content": "4",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me add these numbers together.",
                    "signature": "",
                }
            ],
        },
    ]

    result = anthropic_messages_pt(
        messages=messages,
        model="claude-sonnet-4-5-20250929",
        llm_provider="anthropic",
    )

    assistant_msg = result[1]
    assert isinstance(assistant_msg["content"], list)
    content_types = [block.get("type") for block in assistant_msg["content"]]
    assert "thinking" not in content_types, "unsigned thinking block must still be dropped"


def test_anthropic_messages_pt_drops_unsigned_empty_thinking_block():
    """
    An empty block without a signature is the shape Claude Code replays after a
    non-Anthropic turn, and Anthropic rejects it, so only the missing signature
    decides whether a block is dropped.
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        anthropic_messages_pt,
    )

    result = anthropic_messages_pt(
        messages=[
            {"role": "user", "content": "What's 2+2?"},
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "", "signature": ""}, {"type": "text", "text": "4"}],
            },
        ],
        model="claude-opus-5-5",
        llm_provider="anthropic",
    )

    assistant_msg = result[1]
    assert isinstance(assistant_msg["content"], list)
    assert [block.get("type") for block in assistant_msg["content"]] == ["text"]


_CONTENT_LESS_USER_MESSAGES: Final = ({"role": "user"}, {"role": "user", "content": None})
_CONTENT_LESS_TOOL_MESSAGES: Final = (
    {"role": "tool", "tool_call_id": "call_1"},
    {"role": "tool", "tool_call_id": "call_1", "content": None},
)
_BOSTON_WEATHER_TOOL_CALL_TURN: Final = (
    {"role": "user", "content": "What is the weather in Boston?"},
    {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "Boston"}'},
            }
        ],
    },
)


def _conversation_around(
    content_less_user_message: dict[str, object],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    with_message: Final = [
        {"role": "user", "content": "What is the capital of France?"},
        content_less_user_message,
        {"role": "assistant", "content": "Paris."},
        {"role": "user", "content": "And of Spain?"},
    ]
    without_message: Final = [message for message in with_message if message is not content_less_user_message]
    return validate_and_fix_openai_messages(with_message), validate_and_fix_openai_messages(without_message)


@pytest.mark.parametrize("content_less_user_message", _CONTENT_LESS_USER_MESSAGES)
def test_bedrock_converse_messages_pt_user_message_without_content_adds_no_block(
    content_less_user_message: dict[str, object],
):
    with_message, without_message = _conversation_around(content_less_user_message)

    assert _bedrock_converse_messages_pt(
        messages=with_message, model="anthropic.claude-haiku-4-5", llm_provider="bedrock"
    ) == _bedrock_converse_messages_pt(
        messages=without_message, model="anthropic.claude-haiku-4-5", llm_provider="bedrock"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content_less_user_message", _CONTENT_LESS_USER_MESSAGES)
async def test_bedrock_converse_messages_pt_async_user_message_without_content_adds_no_block(
    content_less_user_message: dict[str, object],
):
    with_message, without_message = _conversation_around(content_less_user_message)

    assert await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=with_message, model="anthropic.claude-haiku-4-5", llm_provider="bedrock"
    ) == await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=without_message, model="anthropic.claude-haiku-4-5", llm_provider="bedrock"
    )


@pytest.mark.parametrize("content_less_tool_message", _CONTENT_LESS_TOOL_MESSAGES)
def test_bedrock_converse_messages_pt_tool_message_without_content_yields_empty_tool_result(
    content_less_tool_message: dict[str, object],
):
    result: Final = _bedrock_converse_messages_pt(
        messages=validate_and_fix_openai_messages([*_BOSTON_WEATHER_TOOL_CALL_TURN, content_less_tool_message]),
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
    )

    tool_result: Final = result[-1]["content"][0]["toolResult"]
    assert result[-1]["role"] == "user"
    assert tool_result["toolUseId"] == "call_1"
    assert tool_result["content"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("content_less_tool_message", _CONTENT_LESS_TOOL_MESSAGES)
async def test_bedrock_converse_messages_pt_async_tool_message_without_content_yields_empty_tool_result(
    content_less_tool_message: dict[str, object],
):
    result: Final = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=validate_and_fix_openai_messages([*_BOSTON_WEATHER_TOOL_CALL_TURN, content_less_tool_message]),
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
    )

    tool_result: Final = result[-1]["content"][0]["toolResult"]
    assert tool_result["toolUseId"] == "call_1"
    assert tool_result["content"] == []


def test_bedrock_converse_messages_pt_blank_user_text_sends_the_continue_message_text():
    continue_message: Final = {"role": "user", "content": "Please continue."}
    blank_last_turn: Final = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi."},
        {"role": "user", "content": "   "},
    ]
    explicit_last_turn: Final = [*blank_last_turn[:2], continue_message]

    assert _bedrock_converse_messages_pt(
        messages=blank_last_turn,
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
        user_continue_message=continue_message,
    ) == _bedrock_converse_messages_pt(
        messages=explicit_last_turn,
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
        user_continue_message=continue_message,
    )


@pytest.mark.parametrize("content_less_user_message", _CONTENT_LESS_USER_MESSAGES)
def test_bedrock_converse_messages_pt_lone_content_less_user_turn_sends_the_continue_message(
    content_less_user_message: dict[str, object],
):
    continue_message: Final = {"role": "user", "content": "Please continue."}

    assert _bedrock_converse_messages_pt(
        messages=validate_and_fix_openai_messages([content_less_user_message]),
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
        user_continue_message=continue_message,
    ) == _bedrock_converse_messages_pt(
        messages=[continue_message],
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
        user_continue_message=continue_message,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("content_less_user_message", _CONTENT_LESS_USER_MESSAGES)
async def test_bedrock_converse_messages_pt_async_lone_content_less_user_turn_continues_under_modify_params(
    content_less_user_message: dict[str, object], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", True)

    assert await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=validate_and_fix_openai_messages([content_less_user_message]),
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
    ) == await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages=[{"role": "user", "content": ""}],
        model="anthropic.claude-haiku-4-5",
        llm_provider="bedrock",
    )


@pytest.mark.parametrize("content_less_user_message", _CONTENT_LESS_USER_MESSAGES)
def test_bedrock_converse_messages_pt_lone_content_less_user_turn_adds_no_block_without_a_continue_message(
    content_less_user_message: dict[str, object], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(litellm, "modify_params", False)

    assert (
        _bedrock_converse_messages_pt(
            messages=validate_and_fix_openai_messages([content_less_user_message]),
            model="anthropic.claude-haiku-4-5",
            llm_provider="bedrock",
        )
        == []
    )


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    publish(litellm.model_cost)


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception as e:
            print(f"Error reloading litellm.proxy.proxy_server: {e}")
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_function_call_non_openai_model():
    try:
        model = "claude-3-5-haiku-20241022"
        messages = [{"role": "user", "content": "what's the weather in sf?"}]
        functions = [
            {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            }
        ]
        response = litellm.completion(model=model, messages=messages, functions=functions)
        pytest.fail(f"An error occurred")
    except Exception as e:
        print(e)
        pass


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_empty_content():
    """
    Make a chat completions request with empty content -> expect this to work
    """
    rules_obj = Rules()

    def completion():
        pass

    function_setup(
        original_function="completion",
        rules_obj=rules_obj,
        start_time=datetime.now(),
        messages=[],
        litellm_call_id=str(uuid.uuid4()),
    )


def _signed_tool_turn(*call_ids: str) -> Sequence[Mapping[str, object]]:
    return [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": f"{call_id}{THOUGHT_SIGNATURE_SEPARATOR}sig{index}",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
                for index, call_id in enumerate(call_ids)
            ],
        },
        *(
            {"role": "tool", "tool_call_id": f"{call_id}{THOUGHT_SIGNATURE_SEPARATOR}sig{index}", "content": "Sunny"}
            for index, call_id in enumerate(call_ids)
        ),
    ]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [("gpt-4", "openai"), ("claude-3-opus", "anthropic"), ("openai/gpt-4", None)],
)
def test_thought_signatures_are_cut_from_every_tool_call_id_for_a_non_gemini_target(model, custom_llm_provider):
    stripped = messages_without_foreign_thought_signatures(
        "acompletion", model, _signed_tool_turn("call_1", "call_2"), custom_llm_provider
    )

    assert stripped is not None
    assert [call["id"] for call in stripped[1]["tool_calls"]] == ["call_1", "call_2"]
    assert [message["tool_call_id"] for message in stripped[2:]] == ["call_1", "call_2"]


@pytest.mark.parametrize(
    ("model", "custom_llm_provider"),
    [("gemini-1.5-pro", "vertex_ai"), ("vertex_ai/gemini-3.8-flash", None), ("gemini/gemini-3.8-flash", None)],
)
def test_thought_signatures_are_kept_for_a_gemini_target(model, custom_llm_provider):
    assert (
        messages_without_foreign_thought_signatures(
            "acompletion", model, _signed_tool_turn("call_1"), custom_llm_provider
        )
        is None
    )


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("vertex_ai/1234567890", "vertex_ai/gemini-3.8-flash"),
        ("vertex_ai/1234567890", None),
        ("vertex_ai/claude-sonnet-4-5", "vertex_ai/gemini-3.8-flash"),
    ],
)
def test_thought_signatures_are_kept_for_a_vertex_target_on_the_gemini_api_without_gemini_in_its_name(
    model: str, base_model: str | None
) -> None:
    assert (
        messages_without_foreign_thought_signatures(
            "acompletion", model, _signed_tool_turn("call_1"), None, base_model=base_model
        )
        is None
    )


@pytest.mark.parametrize(
    ("model", "base_model"),
    [
        ("vertex_ai/claude-sonnet-4-5", None),
        ("openai/1234567890", "gemini/gemini-3.8-flash"),
        ("litellm_proxy/g38flash", None),
    ],
)
def test_thought_signatures_are_cut_for_a_target_not_known_to_reach_gemini(model: str, base_model: str | None) -> None:
    stripped: Final = messages_without_foreign_thought_signatures(
        "acompletion", model, _signed_tool_turn("call_1"), None, base_model=base_model
    )

    assert stripped is not None
    assert [call["id"] for call in stripped[1]["tool_calls"]] == ["call_1"]


def test_thought_signatures_are_cut_from_tool_calls_sent_as_a_tuple() -> None:
    user, assistant, tool = _signed_tool_turn("call_1")
    messages: Final = [user, {**assistant, "tool_calls": tuple(assistant["tool_calls"])}, tool]

    stripped: Final = messages_without_foreign_thought_signatures("acompletion", "gpt-4", messages, "openai")

    assert stripped is not None
    assert [call["id"] for call in stripped[1]["tool_calls"]] == ["call_1"]
    assert stripped[2]["tool_call_id"] == "call_1"


def test_thought_signatures_are_cut_from_messages_sent_as_a_tuple() -> None:
    stripped: Final = messages_without_foreign_thought_signatures(
        "acompletion", "gpt-4", tuple(_signed_tool_turn("call_1")), "openai"
    )

    assert stripped is not None
    assert [call["id"] for call in stripped[1]["tool_calls"]] == ["call_1"]
    assert stripped[2]["tool_call_id"] == "call_1"


def test_messages_without_signed_tool_call_ids_are_left_alone_for_a_non_gemini_target():
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}]

    assert messages_without_foreign_thought_signatures("acompletion", "gpt-4", messages, "openai") is None


@pytest.mark.usefixtures("_vcr_outcome_gate", "isolate_litellm_state", "setup_and_teardown")
def test_proxy_request_setup_keeps_signatures_for_a_model_name_without_gemini_in_it():
    messages = _signed_tool_turn("call_1")

    _, kwargs = function_setup(
        original_function="acompletion",
        rules_obj=Rules(),
        start_time=datetime.now(),
        model="g38flash",
        messages=messages,
        litellm_call_id=str(uuid.uuid4()),
    )

    assert kwargs["messages"] is messages, "the proxy alias must not decide signature stripping before routing"


def test_llama_3_prompt():
    messages = [
        {"role": "system", "content": "You are a good bot"},
        {"role": "user", "content": "Hey, how's it going?"},
    ]
    received_prompt = prompt_factory(model="meta-llama/Meta-Llama-3-8B-Instruct", messages=messages)
    print(f"received_prompt: {received_prompt}")

    expected_prompt = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nYou are a good bot<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHey, how's it going?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"""
    assert received_prompt == expected_prompt


def test_codellama_prompt_format():
    messages = [
        {"role": "system", "content": "You are a good bot"},
        {"role": "user", "content": "Hey, how's it going?"},
    ]
    expected_prompt = "<s>[INST] <<SYS>>\nYou are a good bot\n<</SYS>>\n [/INST]\n[INST] Hey, how's it going? [/INST]\n"
    assert llama_2_chat_pt(messages) == expected_prompt


def test_claude_2_1_pt_formatting():

    messages = [{"role": "user", "content": "Hello"}]
    expected_prompt = "\n\nHuman: Hello\n\nAssistant: "
    assert claude_2_1_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": 'Please return "Hello World" as a JSON object.'},
        {"role": "assistant", "content": "{"},
    ]
    expected_prompt = (
        'You are a helpful assistant.\n\nHuman: Please return "Hello World" as a JSON object.\n\nAssistant: {'
    )
    assert claude_2_1_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "You are a storyteller."},
        {"role": "assistant", "content": "Once upon a time, there "},
    ]
    expected_prompt = "You are a storyteller.\n\nHuman: \n\nAssistant: Once upon a time, there "
    assert claude_2_1_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "System reboot"},
        {"role": "user", "content": "Is everything okay?"},
    ]
    expected_prompt = "System reboot\n\nHuman: Is everything okay?\n\nAssistant: "
    assert claude_2_1_pt(messages) == expected_prompt


def test_anthropic_pt_formatting():

    messages = [{"role": "user", "content": "Hello"}]
    expected_prompt = "\n\nHuman: Hello\n\nAssistant: "
    assert anthropic_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": 'Please return "Hello World" as a JSON object.'},
        {"role": "assistant", "content": "{"},
    ]
    expected_prompt = '\n\nHuman: <admin>You are a helpful assistant.</admin>\n\nHuman: Please return "Hello World" as a JSON object.\n\nAssistant: {'
    assert anthropic_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "You are a storyteller."},
        {"role": "assistant", "content": "Once upon a time, there "},
    ]
    expected_prompt = "\n\nHuman: <admin>You are a storyteller.</admin>\n\nAssistant: Once upon a time, there "
    assert anthropic_pt(messages) == expected_prompt

    messages = [
        {"role": "system", "content": "System reboot"},
        {"role": "user", "content": "Is everything okay?"},
    ]
    expected_prompt = "\n\nHuman: <admin>System reboot</admin>\n\nHuman: Is everything okay?\n\nAssistant: "
    assert anthropic_pt(messages) == expected_prompt


def test_anthropic_messages_nested_pt():

    messages = [
        {"content": [{"text": "here is a task", "type": "text"}], "role": "user"},
        {
            "content": [{"text": "sure happy to help", "type": "text"}],
            "role": "assistant",
        },
        {
            "content": [
                {
                    "text": "Here is a screenshot of the current desktop with the "
                    "mouse coordinates (500, 350). Please select an action "
                    "from the provided schema.",
                    "type": "text",
                }
            ],
            "role": "user",
        },
    ]

    new_messages = anthropic_messages_pt(messages, model="claude-3-sonnet-20240229", llm_provider="anthropic")

    assert isinstance(new_messages[1]["content"][0]["text"], str)


def test_bedrock_tool_calling_pt():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_current_weather",
                "description": "Get the current weather in a given location",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "location": {
                            "type": "string",
                            "description": "The city and state, e.g. San Francisco, CA",
                        },
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                    },
                    "required": ["location"],
                },
            },
        }
    ]
    converted_tools = _bedrock_tools_pt(tools=tools)

    print(converted_tools)
    assert converted_tools[0]["toolSpec"]["name"] == "get_current_weather" and (
        converted_tools[0]["toolSpec"]["inputSchema"]["json"] == tools[0]["function"]["parameters"]
    )


@pytest.mark.parametrize(
    "url, expected_media_type",
    [
        ("data:image/jpeg;base64,1234", "image/jpeg"),
        ("data:application/pdf;base64,1234", "application/pdf"),
        (r"data:image\/jpeg;base64,1234", "image/jpeg"),
    ],
)
def test_base64_image_input(url, expected_media_type):
    response = convert_to_anthropic_image_obj(openai_image_url=url, format=None)

    assert response["media_type"] == expected_media_type


def test_create_anthropic_image_param_with_http_url():
    """Test that HTTP/HTTPS URLs are passed as URL references, not base64."""
    image_param = create_anthropic_image_param("https://example.com/image.jpg", format=None)

    assert image_param["type"] == "image"
    assert image_param["source"]["type"] == "url"
    assert image_param["source"]["url"] == "https://example.com/image.jpg"


def test_create_anthropic_image_param_with_https_url():
    """Test that HTTPS URLs are passed as URL references."""
    image_param = create_anthropic_image_param("https://example.com/image.png", format=None)

    assert image_param["type"] == "image"
    assert image_param["source"]["type"] == "url"
    assert image_param["source"]["url"] == "https://example.com/image.png"


def test_create_anthropic_image_param_with_dict_input():
    """Test that dict input with URL is handled correctly."""
    image_param = create_anthropic_image_param(
        {"url": "https://example.com/image.jpg", "format": "image/jpeg"}, format=None
    )

    assert image_param["type"] == "image"
    assert image_param["source"]["type"] == "url"
    assert image_param["source"]["url"] == "https://example.com/image.jpg"


def test_create_anthropic_image_param_with_base64_data_uri():
    """Test that data URIs are converted to base64."""
    image_param = create_anthropic_image_param("data:image/jpeg;base64,/9j/4AAQSkZJRg==", format=None)

    assert image_param["type"] == "image"
    assert image_param["source"]["type"] == "base64"
    assert image_param["source"]["media_type"] == "image/jpeg"
    assert image_param["source"]["data"] == "/9j/4AAQSkZJRg=="


def test_create_anthropic_image_param_with_format_override():
    """Test that format parameter can override media type."""
    image_param = create_anthropic_image_param("data:image/jpeg;base64,1234", format="image/png")

    assert image_param["type"] == "image"
    assert image_param["source"]["type"] == "base64"
    assert image_param["source"]["media_type"] == "image/png"


def test_anthropic_messages_pt_with_url_image():
    """Test that anthropic_messages_pt correctly handles HTTP/HTTPS URLs as URL references."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": "https://example.com/image.jpg",
                },
            ],
        }
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-3-5-sonnet", llm_provider="anthropic")

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2

    assert result[0]["content"][0]["type"] == "text"

    assert result[0]["content"][1]["type"] == "image"
    assert result[0]["content"][1]["source"]["type"] == "url"
    assert result[0]["content"][1]["source"]["url"] == "https://example.com/image.jpg"


def test_anthropic_messages_pt_with_base64_image():
    """Test that anthropic_messages_pt correctly handles data URIs as base64."""
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What's in this image?"},
                {
                    "type": "image_url",
                    "image_url": "data:image/jpeg;base64,/9j/4AAQSkZJRg==",
                },
            ],
        }
    ]

    result = anthropic_messages_pt(messages=messages, model="claude-3-5-sonnet", llm_provider="anthropic")

    assert len(result) == 1
    assert result[0]["role"] == "user"
    assert isinstance(result[0]["content"], list)
    assert len(result[0]["content"]) == 2

    assert result[0]["content"][1]["type"] == "image"
    assert result[0]["content"][1]["source"]["type"] == "base64"
    assert result[0]["content"][1]["source"]["media_type"] == "image/jpeg"


def test_anthropic_messages_tool_call():
    messages = [
        {
            "role": "user",
            "content": "Would development of a software platform be under ASC 350-40 or ASC 985?",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_call_id": "bc8cb4b6-88c4-4138-8993-3a9d9cd51656",
            "tool_calls": [
                {
                    "id": "bc8cb4b6-88c4-4138-8993-3a9d9cd51656",
                    "function": {
                        "arguments": '{"completed_steps": [], "next_steps": [{"tool_name": "AccountingResearchTool", "description": "Research ASC 350-40 to understand its scope and applicability to software development."}, {"tool_name": "AccountingResearchTool", "description": "Research ASC 985 to understand its scope and applicability to software development."}, {"tool_name": "AccountingResearchTool", "description": "Compare the scopes of ASC 350-40 and ASC 985 to determine which is more applicable to software platform development."}], "learnings": [], "potential_issues": ["The distinction between the two standards might not be clear-cut for all types of software development.", "There might be specific circumstances or details about the software platform that could affect which standard applies."], "missing_info": ["Specific details about the type of software platform being developed (e.g., for internal use or for sale).", "Whether the entity developing the software is also the end-user or if it\'s being developed for external customers."], "done": false, "required_formatting": null}',
                        "name": "TaskPlanningTool",
                    },
                    "type": "function",
                }
            ],
        },
        {
            "role": "function",
            "content": '{"completed_steps":[],"next_steps":[{"tool_name":"AccountingResearchTool","description":"Research ASC 350-40 to understand its scope and applicability to software development."},{"tool_name":"AccountingResearchTool","description":"Research ASC 985 to understand its scope and applicability to software development."},{"tool_name":"AccountingResearchTool","description":"Compare the scopes of ASC 350-40 and ASC 985 to determine which is more applicable to software platform development."}],"formatting_step":null}',
            "name": "TaskPlanningTool",
            "tool_call_id": "bc8cb4b6-88c4-4138-8993-3a9d9cd51656",
        },
    ]

    translated_messages = anthropic_messages_pt(messages, model="claude-3-sonnet-20240229", llm_provider="anthropic")

    print(translated_messages)

    assert translated_messages[-1]["content"][0]["tool_use_id"] == "bc8cb4b6-88c4-4138-8993-3a9d9cd51656"


def test_anthropic_cache_controls_pt():
    "see anthropic docs for this: https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching#continuing-a-multi-turn-conversation"
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "What are the key terms and conditions in this agreement?",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Certainly! the key terms and conditions are the following: the contract is 1 year long for $10/mo",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    translated_messages = anthropic_messages_pt(messages, model="claude-3-5-sonnet-20240620", llm_provider="anthropic")

    for i, msg in enumerate(translated_messages):
        if i == 0:
            assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}
        elif i == 1:
            assert "cache_controls" not in msg["content"][0]
        elif i == 2:
            assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}
        elif i == 3:
            assert msg["content"][0]["cache_control"] == {"type": "ephemeral"}

    print("translated_messages: ", translated_messages)


def test_anthropic_cache_controls_tool_calls_pt():
    """
    Tests that cache_control is properly set in tool_calls when converting messages
    for the Anthropic API.
    """
    messages = [
        {
            "role": "user",
            "content": "Can you help me get the weather?",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "weather-tool-id-123",
                    "function": {
                        "arguments": '{"location": "San Francisco"}',
                        "name": "get_weather",
                    },
                    "type": "function",
                }
            ],
            "cache_control": {"type": "ephemeral"},
        },
        {
            "role": "function",
            "content": '{"temperature": 72, "unit": "fahrenheit", "description": "sunny"}',
            "name": "get_weather",
            "tool_call_id": "weather-tool-id-123",
            "cache_control": {"type": "ephemeral"},
        },
    ]

    translated_messages = anthropic_messages_pt(messages, model="claude-3-sonnet-20240229", llm_provider="anthropic")

    print("Translated tool call messages:", translated_messages)

    assert translated_messages[0]["role"] == "user"

    assert translated_messages[1]["role"] == "assistant"
    for content_item in translated_messages[1]["content"]:
        if content_item["type"] == "tool_use":
            assert "cache_control" not in content_item
            assert content_item["name"] == "get_weather"

    assert translated_messages[2]["role"] == "user"
    for content_item in translated_messages[2]["content"]:
        if content_item["type"] == "tool_result":
            assert content_item["cache_control"] == {"type": "ephemeral"}


@pytest.mark.parametrize("provider", ["bedrock", "anthropic"])
def test_bedrock_parallel_tool_calling_pt(provider):
    """
    Make sure parallel tool call blocks are merged correctly - https://github.com/BerriAI/litellm/issues/5277
    """
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )
    from litellm.types.utils import ChatCompletionMessageToolCall, Function, Message

    messages = [
        {
            "role": "user",
            "content": "What's the weather like in San Francisco, Tokyo, and Paris? - give me 3 responses",
        },
        Message(
            content="Here are the current weather conditions for San Francisco, Tokyo, and Paris:",
            role="assistant",
            tool_calls=[
                ChatCompletionMessageToolCall(
                    index=1,
                    function=Function(
                        arguments='{"city": "New York"}',
                        name="get_current_weather",
                    ),
                    id="tooluse_XcqEBfm8R-2YVaPhDUHsPQ",
                    type="function",
                ),
                ChatCompletionMessageToolCall(
                    index=2,
                    function=Function(
                        arguments='{"city": "London"}',
                        name="get_current_weather",
                    ),
                    id="tooluse_VB9nk7UGRniVzGcaj6xrAQ",
                    type="function",
                ),
            ],
            function_call=None,
        ),
        {
            "tool_call_id": "tooluse_XcqEBfm8R-2YVaPhDUHsPQ",
            "role": "tool",
            "name": "get_current_weather",
            "content": "25 degrees celsius.",
        },
        {
            "tool_call_id": "tooluse_VB9nk7UGRniVzGcaj6xrAQ",
            "role": "tool",
            "name": "get_current_weather",
            "content": "28 degrees celsius.",
        },
    ]

    if provider == "bedrock":
        translated_messages = _bedrock_converse_messages_pt(
            messages=messages,
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            llm_provider="bedrock",
        )
    else:
        translated_messages = anthropic_messages_pt(
            messages=messages,
            model="claude-3-sonnet-20240229-v1:0",
            llm_provider=provider,
        )
    print(translated_messages)

    number_of_messages = len(translated_messages)

    assert translated_messages[number_of_messages - 1]["role"] != translated_messages[number_of_messages - 2]["role"]


def test_vertex_only_image_user_message():
    base64_image = "/9j/2wCEAAgGBgcGBQ"

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                },
            ],
        },
    ]

    response = gemini_convert_messages_with_history(messages=messages, model="gemini-1.5-pro")

    expected_response = [
        {
            "role": "user",
            "parts": [
                {
                    "inline_data": {
                        "data": "/9j/2wCEAAgGBgcGBQ",
                        "mime_type": "image/jpeg",
                    }
                },
                {"text": " "},
            ],
        }
    ]

    assert len(response) == len(expected_response)
    for idx, content in enumerate(response):
        assert content == expected_response[idx], "Invalid gemini input. Got={}, Expected={}".format(
            content, expected_response[idx]
        )


def test_no_messages_yields_user_text():
    """
    Test that contents are not empty and have text when called without messages
    This is to support blha blah
    """
    messages: List[AllMessageValues] = []

    contents = gemini_convert_messages_with_history(messages=messages)

    expected_output = [{"role": "user", "parts": [{"text": " "}]}]

    assert contents == expected_output


def test_convert_url(monkeypatch):
    import base64
    from unittest.mock import MagicMock

    import httpx

    from litellm.litellm_core_utils.prompt_templates.image_handling import (
        in_memory_cache,
    )

    url = "https://picsum.photos/id/237/200/300"
    image_bytes = b"\x89PNG\r\n\x1a\nfake-png-bytes"

    mock_client = MagicMock()
    mock_client.get.return_value = httpx.Response(200, content=image_bytes, headers={"Content-Type": "image/png"})

    monkeypatch.setattr(litellm, "user_url_validation", False, raising=False)
    monkeypatch.setattr(litellm, "module_level_client", mock_client, raising=False)
    in_memory_cache.flush_cache()

    result = convert_url_to_base64(url)

    expected = "data:image/png;base64," + base64.b64encode(image_bytes).decode("utf-8")
    assert result == expected
    mock_client.get.assert_called_once()


def test_convert_generic_image_chunk_to_openai_image_obj_preserves_data_uri():
    image_chunk: Final = {
        "type": "base64",
        "media_type": "image/jpeg",
        "data": "/9j/4AAQSkZJRg==",
    }

    converted: Final = convert_generic_image_chunk_to_openai_image_obj(image_chunk)

    assert converted == "data:image/jpeg;base64,/9j/4AAQSkZJRg=="


def test_azure_tool_call_invoke_helper():
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather in Copenhagen?"},
        {"role": "assistant", "function_call": {"name": "get_weather"}},
    ]

    transformed_messages = litellm.AzureOpenAIConfig().transform_request(
        model="gpt-4o",
        messages=messages,
        optional_params={},
        litellm_params={},
        headers={},
    )

    assert transformed_messages["messages"] == [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather in Copenhagen?"},
        {
            "role": "assistant",
            "function_call": {"name": "get_weather", "arguments": ""},
        },
    ]


@pytest.mark.parametrize(
    "messages, expected_messages, user_continue_message, assistant_continue_message",
    [
        (
            [
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Hello! How can I assist you today?"},
                {"role": "user", "content": "What is Databricks?"},
                {"role": "user", "content": "What is Azure?"},
                {"role": "assistant", "content": "I don't know anyything, do you?"},
            ],
            [
                {"role": "user", "content": "Hello!"},
                {
                    "role": "assistant",
                    "content": "Hello! How can I assist you today?",
                },
                {"role": "user", "content": "What is Databricks?"},
                {
                    "role": "assistant",
                    "content": "Please continue.",
                },
                {"role": "user", "content": "What is Azure?"},
                {
                    "role": "assistant",
                    "content": "I don't know anyything, do you?",
                },
                {
                    "role": "user",
                    "content": "Please continue.",
                },
            ],
            None,
            None,
        ),
        (
            [
                {"role": "user", "content": "Hello!"},
            ],
            [
                {"role": "user", "content": "Hello!"},
            ],
            None,
            None,
        ),
        (
            [
                {"role": "user", "content": "Hello!"},
                {"role": "user", "content": "What is Databricks?"},
            ],
            [
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Please continue."},
                {"role": "user", "content": "What is Databricks?"},
            ],
            None,
            None,
        ),
        (
            [
                {"role": "user", "content": "Hello!"},
                {"role": "user", "content": "What is Databricks?"},
                {"role": "user", "content": "What is Azure?"},
            ],
            [
                {"role": "user", "content": "Hello!"},
                {"role": "assistant", "content": "Please continue."},
                {"role": "user", "content": "What is Databricks?"},
                {
                    "role": "assistant",
                    "content": "Please continue.",
                },
                {"role": "user", "content": "What is Azure?"},
            ],
            None,
            None,
        ),
        (
            [
                {"role": "user", "content": "Hello!"},
                {
                    "role": "assistant",
                    "content": "Hello! How can I assist you today?",
                },
                {"role": "user", "content": "What is Databricks?"},
                {"role": "user", "content": "What is Azure?"},
                {"role": "assistant", "content": "I don't know anyything, do you?"},
                {"role": "assistant", "content": "I can't repeat sentences."},
            ],
            [
                {"role": "user", "content": "Hello!"},
                {
                    "role": "assistant",
                    "content": "Hello! How can I assist you today?",
                },
                {"role": "user", "content": "What is Databricks?"},
                {
                    "role": "assistant",
                    "content": "Please continue",
                },
                {"role": "user", "content": "What is Azure?"},
                {
                    "role": "assistant",
                    "content": "I don't know anyything, do you?",
                },
                {
                    "role": "user",
                    "content": "Ok",
                },
                {
                    "role": "assistant",
                    "content": "I can't repeat sentences.",
                },
                {"role": "user", "content": "Ok"},
            ],
            {
                "role": "user",
                "content": "Ok",
            },
            {
                "role": "assistant",
                "content": "Please continue",
            },
        ),
    ],
)
def test_ensure_alternating_roles(messages, expected_messages, user_continue_message, assistant_continue_message):
    messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=assistant_continue_message,
        user_continue_message=user_continue_message,
        ensure_alternating_roles=True,
    )

    print(messages)

    assert messages == expected_messages


@pytest.mark.parametrize(
    "messages",
    [
        pytest.param([{"role": "assistant", "content": "Hello!"}], id="before_a_first_assistant_message"),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "assistant", "content": "Still there?"},
            ],
            id="between_adjacent_assistant_messages",
        ),
        pytest.param(
            [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello!"},
                {"role": "tool", "tool_call_id": "call_1", "content": "42"},
                {"role": "assistant", "content": "Still there?"},
            ],
            id="between_assistant_messages_split_by_a_tool_result",
        ),
        pytest.param(
            [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            id="after_a_last_assistant_message",
        ),
        pytest.param(
            [{"role": "user", "content": "Hi"}, {"role": "user", "content": "Anyone there?"}],
            id="between_adjacent_user_messages",
        ),
    ],
)
def test_folding_a_system_prompt_into_an_inserted_continue_message_never_changes_a_later_request(
    messages: list[dict[str, str]],
) -> None:
    def completion_messages() -> list[dict[str, str]]:
        return get_completion_messages(
            messages=messages,
            assistant_continue_message=None,
            user_continue_message=None,
            ensure_alternating_roles=True,
        )

    first: Final = completion_messages()
    untouched: Final = json.loads(json.dumps(first))
    for inserted in (message for message in first if message not in messages):
        map_system_message_pt([{"role": "system", "content": "First tenant secret"}, inserted])

    assert completion_messages() == untouched


_STRICT_TEMPLATE_API_BASE: Final = "https://strict-template.example.com/v1"
_STRICT_TEMPLATE_REPLY: Final = {
    "id": "chatcmpl-strict",
    "object": "chat.completion",
    "created": 0,
    "model": "strict-template-model",
    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.parametrize(
    "user_continue_message", [None, {"role": "user", "content": "Keep going"}], ids=["default", "configured"]
)
def test_a_system_prompt_folded_into_the_continue_message_never_reaches_a_later_request(
    respx_mock: respx.MockRouter, user_continue_message: dict[str, str] | None
) -> None:
    route: Final = respx_mock.post(f"{_STRICT_TEMPLATE_API_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_STRICT_TEMPLATE_REPLY)
    )

    def send(messages: list[dict[str, str]]) -> None:
        litellm.completion(
            model="openai/strict-template-model",
            api_base=_STRICT_TEMPLATE_API_BASE,
            api_key="test-key",
            messages=messages,
            ensure_alternating_roles=True,
            supports_system_message=False,
            user_continue_message=user_continue_message,
        )

    send(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "system", "content": "First tenant secret"},
            {"role": "assistant", "content": "Anything else?"},
        ]
    )
    send([{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}])

    assert "First tenant secret" not in json.dumps(json.loads(route.calls.last.request.read())["messages"])


def test_ensure_alternating_roles_with_tool_calls():
    """Fixes Regression in #18685"""
    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "content": "72F, sunny"},
        {"role": "assistant", "content": "It's 72F and sunny in NYC."},
        {"role": "user", "content": "What about tomorrow?"},
        {"role": "user", "content": "And the day after?"},
        {"role": "user", "content": "What about next week?"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_123", "content": "72F, sunny"},
        {"role": "assistant", "content": "It's 72F and sunny in NYC."},
        {"role": "user", "content": "What about tomorrow?"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "And the day after?"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "What about next week?"},
    ]


def test_ensure_alternating_roles_three_consecutive_assistants():
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "A1"},
        {"role": "assistant", "content": "A2"},
        {"role": "assistant", "content": "A3"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Please continue."},
        {"role": "assistant", "content": "A2"},
        {"role": "user", "content": "Please continue."},
        {"role": "assistant", "content": "A3"},
        {"role": "user", "content": "Please continue."},
    ]


def test_ensure_alternating_roles_inserts_assistant_continue_across_tool_chain():
    """[user, assistant(tc), tool, user] gets assistant_continue before the second user."""
    messages = [
        {"role": "user", "content": "Search for X"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "results"},
        {"role": "user", "content": "Thanks, now do Y"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "Search for X"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "results"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "Thanks, now do Y"},
    ]


def test_ensure_alternating_roles_assistant_tool_call_then_assistant():
    """
    Malformed [assistant(tc), assistant(no-tc), user]:
    user_continue inserts break between adjacents, then assistant_continue
    fills the counted-sequence gap.
    """
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "assistant", "content": "Here's what I found."},
        {"role": "user", "content": "Thanks"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "Please continue."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "Please continue."},
        {"role": "assistant", "content": "Here's what I found."},
        {"role": "user", "content": "Thanks"},
    ]


def test_ensure_alternating_roles_trailing_tool_call_assistant():
    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                    },
                }
            ],
        },
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_abc",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}',
                    },
                }
            ],
        },
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "Please continue."},
    ]


def test_ensure_alternating_roles_multiple_tool_results():
    """[user, assistant(tc), tool, tool, user] — multiple tool results before next user."""
    messages = [
        {"role": "user", "content": "Search for X and Y"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_x", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "search_y", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result X"},
        {"role": "tool", "tool_call_id": "c2", "content": "result Y"},
        {"role": "user", "content": "Thanks"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "Search for X and Y"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_x", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "search_y", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "result X"},
        {"role": "tool", "tool_call_id": "c2", "content": "result Y"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "Thanks"},
    ]


def test_ensure_alternating_roles_chained_tool_calls():
    """[user, assistant(tc), tool, assistant(tc), tool, user] — chained tool calls."""
    messages = [
        {"role": "user", "content": "Do multi-step task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "step1", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "step1 done"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "step2", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "step2 done"},
        {"role": "user", "content": "What happened?"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "user", "content": "Do multi-step task"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "step1", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "step1 done"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "step2", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "step2 done"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "What happened?"},
    ]


def test_ensure_alternating_roles_system_prefix_with_tool_chain():
    """[system, user, assistant(tc), tool, user] — system prefix doesn't interfere."""
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Search for X"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "results"},
        {"role": "user", "content": "Thanks"},
    ]

    transformed_messages = get_completion_messages(
        messages=messages,
        assistant_continue_message=None,
        user_continue_message=None,
        ensure_alternating_roles=True,
    )

    assert transformed_messages == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Search for X"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "results"},
        {"role": "assistant", "content": "Please continue."},
        {"role": "user", "content": "Thanks"},
    ]


def test_just_system_message():
    from litellm.litellm_core_utils.prompt_templates.factory import (
        _bedrock_converse_messages_pt,
    )

    with pytest.raises(litellm.BadRequestError) as e:
        _bedrock_converse_messages_pt(
            messages=[],
            model="anthropic.claude-3-sonnet-20240229-v1:0",
            llm_provider="bedrock",
        )

    assert "bedrock requires at least one non-system message" in str(e.value)


def test_hf_chat_template():
    from litellm.litellm_core_utils.prompt_templates.factory import (
        hf_chat_template,
    )

    model = "llama/arn:aws:bedrock:us-east-1:1234:imported-model/45d34re"
    litellm.register_prompt_template(
        model=model,
        tokenizer_config={
            "add_bos_token": True,
            "add_eos_token": False,
            "bos_token": {
                "__type": "AddedToken",
                "content": "",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "clean_up_tokenization_spaces": False,
            "eos_token": {
                "__type": "AddedToken",
                "content": "",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "legacy": True,
            "model_max_length": 16384,
            "pad_token": {
                "__type": "AddedToken",
                "content": "",
                "lstrip": False,
                "normalized": True,
                "rstrip": False,
                "single_word": False,
            },
            "sp_model_kwargs": {},
            "unk_token": None,
            "tokenizer_class": "LlamaTokenizerFast",
            "chat_template": "{% if not add_generation_prompt is defined %}{% set add_generation_prompt = false %}{% endif %}{% set ns = namespace(is_first=false, is_tool=false, is_output_first=true, system_prompt='') %}{%- for message in messages %}{%- if message['role'] == 'system' %}{% set ns.system_prompt = message['content'] %}{%- endif %}{%- endfor %}{{bos_token}}{{ns.system_prompt}}{%- for message in messages %}{%- if message['role'] == 'user' %}{%- set ns.is_tool = false -%}{{' ' + message['content']}}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is none %}{%- set ns.is_tool = false -%}{%- for tool in message['tool_calls']%}{%- if not ns.is_first %}{{' ' + tool['type'] + ' ' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + ' '}}{%- set ns.is_first = true -%}{%- else %}{{' ' + tool['type'] + ' ' + tool['function']['name'] + '\n' + '```json' + '\n' + tool['function']['arguments'] + '\n' + '```' + ' '}}{{' '}}{%- endif %}{%- endfor %}{%- endif %}{%- if message['role'] == 'assistant' and message['content'] is not none %}{%- if ns.is_tool %}{{' ' + message['content'] + ' '}}{%- set ns.is_tool = false -%}{%- else %}{% set content = message['content'] %}{% if '</think>' in content %}{% set content = content.split('</think>')[-1] %}{% endif %}{{' ' + content + ' '}}{%- endif %}{%- endif %}{%- if message['role'] == 'tool' %}{%- set ns.is_tool = true -%}{%- if ns.is_output_first %}{{' ' + message['content'] + ' '}}{%- set ns.is_output_first = false %}{%- else %}{{' ' + message['content'] + ' '}}{%- endif %}{%- endif %}{%- endfor -%}{% if ns.is_tool %}{{' '}}{% endif %}{% if add_generation_prompt and not ns.is_tool %}{{' '}}{% endif %}",
        },
    )

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is the weather in Copenhagen?"},
    ]
    chat_template = hf_chat_template(model=model, messages=messages)
    print(chat_template)
    assert chat_template.rstrip() == "You are a helpful assistant. What is the weather in Copenhagen?"


def test_ollama_pt():
    from litellm.litellm_core_utils.prompt_templates.factory import ollama_pt

    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"},
    ]
    prompt = ollama_pt(model="ollama/llama3.1", messages=messages)
    print(prompt)
    assert "You are a helpful assistant." in prompt["prompt"] and "Hello!" in prompt["prompt"]


def test_convert_to_anthropic_tool_invoke_regular_tool():
    """Test that regular tool_use is converted correctly."""
    tool_calls = [
        {
            "id": "toolu_01ABC123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "San Francisco"}',
            },
        }
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls)

    assert len(result) == 1
    assert result[0]["type"] == "tool_use"
    assert result[0]["id"] == "toolu_01ABC123"
    assert result[0]["name"] == "get_weather"
    assert result[0]["input"] == {"location": "San Francisco"}


def test_convert_to_anthropic_tool_invoke_sanitizes_invalid_ids():
    """Test that tool_use IDs with invalid characters are sanitized.

    Anthropic requires tool_use_id to match ^[a-zA-Z0-9_-]+$.
    IDs from external frameworks (e.g. MiniMax) may contain characters
    like colons that violate this pattern.
    """
    tool_calls = [
        {
            "id": "sessions_history:183",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "Boston"}',
            },
        },
        {
            "id": "composio.NOTION_SEARCH",
            "type": "function",
            "function": {
                "name": "search_notes",
                "arguments": '{"query": "test"}',
            },
        },
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls)

    assert len(result) == 2

    assert result[0]["id"] == "sessions_history_183"

    assert result[1]["id"] == "composio_NOTION_SEARCH"

    valid_tool_calls = [
        {
            "id": "toolu_01ABC-xyz_123",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"location": "NYC"}',
            },
        }
    ]
    valid_result = convert_to_anthropic_tool_invoke(valid_tool_calls)
    assert valid_result[0]["id"] == "toolu_01ABC-xyz_123"


def test_convert_to_anthropic_tool_invoke_server_tool():
    """
    A server tool call (srvtoolu_) with no stored result and no client answer is
    the unrun call a pause_turn response ends on, so it is replayed as a
    server_tool_use for Anthropic to run when the client resends the turn.
    An answered one degrades to tool_use, covered by
    test_convert_to_anthropic_tool_invoke_degrades_unpaired_server_tool_use.
    """
    tool_calls = [
        {
            "id": "srvtoolu_01ABC123",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": '{"query": "elephant weight"}',
            },
        }
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls)

    assert result == [
        {
            "type": "server_tool_use",
            "id": "srvtoolu_01ABC123",
            "name": "web_search",
            "input": {"query": "elephant weight"},
        }
    ]


def test_convert_to_anthropic_tool_invoke_with_web_search_results():
    """
    Test that web_search_tool_result is included after server_tool_use.

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    """
    tool_calls = [
        {
            "id": "srvtoolu_01ABC123",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": '{"query": "elephant weight"}',
            },
        }
    ]

    web_search_results = [
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01ABC123",
            "content": [
                {
                    "type": "web_search_result",
                    "url": "https://example.com",
                    "title": "Elephant Facts",
                    "snippet": "Elephants weigh 5000 kg",
                }
            ],
        }
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls, web_search_results=web_search_results)

    assert len(result) == 2

    assert result[0]["type"] == "server_tool_use"
    assert result[0]["id"] == "srvtoolu_01ABC123"

    assert result[1]["type"] == "web_search_tool_result"
    assert result[1]["tool_use_id"] == "srvtoolu_01ABC123"


def test_convert_to_anthropic_tool_invoke_mixed_tools():
    """
    Test that mixed server and regular tools are reconstructed correctly.

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    """
    tool_calls = [
        {
            "id": "srvtoolu_01ABC123",
            "type": "function",
            "function": {
                "name": "web_search",
                "arguments": '{"query": "elephant weight"}',
            },
        },
        {
            "id": "toolu_01XYZ789",
            "type": "function",
            "function": {"name": "add_numbers", "arguments": '{"a": 5000, "b": 100}'},
        },
    ]

    web_search_results = [
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_01ABC123",
            "content": [{"url": "https://example.com", "title": "Test"}],
        }
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls, web_search_results=web_search_results)

    assert len(result) == 3

    assert result[0]["type"] == "server_tool_use"
    assert result[0]["id"] == "srvtoolu_01ABC123"

    assert result[1]["type"] == "web_search_tool_result"

    assert result[2]["type"] == "tool_use"
    assert result[2]["id"] == "toolu_01XYZ789"


def test_anthropic_messages_pt_with_server_tool_use():
    """
    Test that anthropic_messages_pt correctly reconstructs server_tool_use from provider_specific_fields.

    Fixes: https://github.com/BerriAI/litellm/issues/17737
    """
    messages = [
        {"role": "user", "content": "Search for elephant weight and add 100"},
        {
            "role": "assistant",
            "content": "Let me search for that.",
            "tool_calls": [
                {
                    "id": "srvtoolu_01ABC123",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "elephant weight"}',
                    },
                },
                {
                    "id": "toolu_01XYZ789",
                    "type": "function",
                    "function": {
                        "name": "add_numbers",
                        "arguments": '{"a": 5000, "b": 100}',
                    },
                },
            ],
            "provider_specific_fields": {
                "web_search_results": [
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_01ABC123",
                        "content": [
                            {
                                "url": "https://example.com",
                                "title": "Test",
                                "snippet": "5000 kg",
                            }
                        ],
                    }
                ]
            },
        },
        {"role": "tool", "tool_call_id": "toolu_01XYZ789", "content": "5100"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]

    types = [c.get("type") for c in content]
    assert "text" in types
    assert "server_tool_use" in types
    assert "web_search_tool_result" in types
    assert "tool_use" in types

    server_tool = next(c for c in content if c.get("type") == "server_tool_use")
    assert server_tool["id"] == "srvtoolu_01ABC123"

    server_idx = types.index("server_tool_use")
    web_result_idx = types.index("web_search_tool_result")
    assert web_result_idx == server_idx + 1

    tool_use = next(c for c in content if c.get("type") == "tool_use")
    assert tool_use["id"] == "toolu_01XYZ789"


def test_convert_to_anthropic_tool_invoke_with_tool_results():
    """
    Test that non-web-search *_tool_result blocks (e.g. bash_code_execution_tool_result)
    stored in provider_specific_fields["tool_results"] are paired with their server_tool_use
    block when reconstructing assistant history.

    Regression for: server tool result blocks dropped on multi-turn replay
    (bash_code_execution_tool_result, text_editor_code_execution_tool_result, etc.)
    """
    tool_calls = [
        {
            "id": "srvtoolu_01BASH",
            "type": "function",
            "function": {
                "name": "bash_code_execution",
                "arguments": '{"command": "python3 -c \\"print(2)\\""}',
            },
        }
    ]

    tool_results = [
        {
            "type": "bash_code_execution_tool_result",
            "tool_use_id": "srvtoolu_01BASH",
            "content": {
                "type": "bash_code_execution_result",
                "stdout": "2\n",
                "stderr": "",
                "return_code": 0,
                "content": [],
            },
        }
    ]

    result = convert_to_anthropic_tool_invoke(tool_calls, tool_results=tool_results)

    assert len(result) == 2

    assert result[0]["type"] == "server_tool_use"
    assert result[0]["id"] == "srvtoolu_01BASH"
    assert result[0]["name"] == "bash_code_execution"

    assert result[1]["type"] == "bash_code_execution_tool_result"
    assert result[1]["tool_use_id"] == "srvtoolu_01BASH"


def test_anthropic_messages_pt_raw_bash_tool_result_passthrough():
    """
    Test that raw assistant content lists containing bash_code_execution_tool_result
    blocks are passed through intact to Anthropic.

    Regression: the raw-block passthrough only handled tool_search_tool_result;
    bash_code_execution_tool_result and other *_tool_result types were silently dropped.
    """
    messages = [
        {"role": "user", "content": "What is 1+1?"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01BASH",
                    "name": "bash_code_execution",
                    "input": {"command": 'python3 -c "print(1+1)"'},
                },
                {
                    "type": "bash_code_execution_tool_result",
                    "tool_use_id": "srvtoolu_01BASH",
                    "content": {
                        "type": "bash_code_execution_result",
                        "stdout": "2\n",
                        "stderr": "",
                        "return_code": 0,
                        "content": [],
                    },
                },
                {"type": "text", "text": "The answer is 2."},
            ],
        },
        {"role": "user", "content": "Thanks!"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]
    types = [c.get("type") for c in content]

    assert "server_tool_use" in types, "server_tool_use block must be preserved"
    assert "bash_code_execution_tool_result" in types, "bash_code_execution_tool_result block must not be dropped"
    assert "text" in types

    srv_idx = types.index("server_tool_use")
    result_idx = types.index("bash_code_execution_tool_result")
    assert result_idx == srv_idx + 1

    bash_result = next(c for c in content if c.get("type") == "bash_code_execution_tool_result")
    assert bash_result["tool_use_id"] == "srvtoolu_01BASH"


def test_anthropic_messages_pt_with_bash_tool_result_in_provider_specific_fields():
    """
    Test that anthropic_messages_pt correctly reconstructs bash_code_execution_tool_result
    from provider_specific_fields["tool_results"] when replaying LiteLLM response objects.

    Regression: only web_search_results were read from provider_specific_fields;
    tool_results (bash_code_execution_tool_result, etc.) were silently lost.
    """
    messages = [
        {"role": "user", "content": "What is 1+1?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "srvtoolu_01BASH",
                    "type": "function",
                    "function": {
                        "name": "bash_code_execution",
                        "arguments": '{"command": "python3 -c \\"print(1+1)\\""}',
                    },
                }
            ],
            "provider_specific_fields": {
                "tool_results": [
                    {
                        "type": "bash_code_execution_tool_result",
                        "tool_use_id": "srvtoolu_01BASH",
                        "content": {
                            "type": "bash_code_execution_result",
                            "stdout": "2\n",
                            "stderr": "",
                            "return_code": 0,
                            "content": [],
                        },
                    }
                ]
            },
        },
        {"role": "user", "content": "Thanks!"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]
    types = [c.get("type") for c in content]

    assert "server_tool_use" in types, "server_tool_use block must be reconstructed"
    assert "bash_code_execution_tool_result" in types, (
        "bash_code_execution_tool_result must be paired from provider_specific_fields['tool_results']"
    )

    srv_idx = types.index("server_tool_use")
    result_idx = types.index("bash_code_execution_tool_result")
    assert result_idx == srv_idx + 1

    srv = next(c for c in content if c.get("type") == "server_tool_use")
    assert srv["id"] == "srvtoolu_01BASH"
    bash_result = next(c for c in content if c.get("type") == "bash_code_execution_tool_result")
    assert bash_result["tool_use_id"] == "srvtoolu_01BASH"


def test_parse_tool_call_arguments_valid_json():
    """Test that valid JSON is parsed correctly."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    result = parse_tool_call_arguments('{"city": "Paris", "units": "celsius"}')
    assert result == {"city": "Paris", "units": "celsius"}


def test_parse_tool_call_arguments_empty_input():
    """Test that None/empty input returns empty dict."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    assert parse_tool_call_arguments(None) == {}
    assert parse_tool_call_arguments("") == {}


def test_parse_tool_call_arguments_malformed_json():
    """Test that malformed JSON raises ValueError with context."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    with pytest.raises(ValueError, match="Failed to parse tool call arguments for tool 'load_skill") as exc_info:
        parse_tool_call_arguments(
            '{"skill_name": "pptx',
            tool_name="load_skill",
            context="Anthropic tool invoke",
        )

    error_msg = str(exc_info.value)
    assert "load_skill" in error_msg
    assert "Anthropic tool invoke" in error_msg
    assert '{"skill_name": "pptx' in error_msg
    assert "Unterminated string" in error_msg


def test_convert_to_anthropic_tool_invoke_malformed_json():
    """
    Test that convert_to_anthropic_tool_invoke raises ValueError with context
    when tool arguments contain malformed JSON.

    Fixes: https://github.com/BerriAI/litellm/issues/18920
    """
    tool_calls = [
        {
            "id": "toolu_01_invalid",
            "type": "function",
            "function": {
                "name": "bad_tool",
                "arguments": '{"truncated',
            },
        }
    ]

    with pytest.raises(ValueError, match="Failed to parse tool call arguments for tool 'bad_tool") as exc_info:
        convert_to_anthropic_tool_invoke(tool_calls)

    error_msg = str(exc_info.value)
    assert "bad_tool" in error_msg
    assert '{"truncated' in error_msg


def test_attempt_json_repair_missing_closing_brace():
    """Repair JSON truncated with a missing closing brace (issue #22312)."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    truncated = '{"command": ["bash","-lc","find /x/repos -name \'messages.py\' -type f"]'
    result = _attempt_json_repair(truncated)
    assert result is not None
    assert result["command"] == [
        "bash",
        "-lc",
        "find /x/repos -name 'messages.py' -type f",
    ]


def test_attempt_json_repair_missing_bracket_and_brace():
    """Repair JSON truncated with both missing ] and }."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    truncated = '{"items": [1, 2, 3'
    result = _attempt_json_repair(truncated)
    assert result is not None
    assert result["items"] == [1, 2, 3]


def test_attempt_json_repair_trailing_comma():
    """Repair JSON with a trailing comma before missing close."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    truncated = '{"a": 1, "b": 2,'
    result = _attempt_json_repair(truncated)
    assert result is not None
    assert result == {"a": 1, "b": 2}


def test_attempt_json_repair_returns_none_for_unterminated_string():
    """Cannot repair an unterminated string — returns None."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    assert _attempt_json_repair('{"key": "incomplete value') is None


def test_attempt_json_repair_returns_none_for_valid_json():
    """Valid JSON has no unmatched brackets — returns None (no repair needed)."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    assert _attempt_json_repair('{"key": "value"}') is None


def test_attempt_json_repair_returns_none_for_empty():
    """Empty / whitespace input returns None."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    assert _attempt_json_repair("") is None
    assert _attempt_json_repair("   ") is None


def test_attempt_json_repair_interleaved_nesting():
    """Repair JSON with interleaved {} and [] nesting."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    truncated = '{"a": [{"b": 2'
    result = _attempt_json_repair(truncated)
    assert result is not None
    assert result == {"a": [{"b": 2}]}


def test_attempt_json_repair_deeply_nested():
    """Repair deeply nested truncated JSON."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        _attempt_json_repair,
    )

    truncated = '{"x": {"y": [1, {"z": [2, 3'
    result = _attempt_json_repair(truncated)
    assert result is not None
    assert result == {"x": {"y": [1, {"z": [2, 3]}]}}


def test_parse_tool_call_arguments_whitespace_only():
    """Whitespace-only input returns empty dict."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    assert parse_tool_call_arguments("   ") == {}
    assert parse_tool_call_arguments("\n") == {}


def test_parse_tool_call_arguments_non_object_json():
    """Non-object JSON (list, string, number) is returned as-is (no wrapping)."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    result = parse_tool_call_arguments("[1, 2, 3]")
    assert result == [1, 2, 3]


def test_parse_tool_call_arguments_repairs_truncated_json():
    """parse_tool_call_arguments should repair truncated JSON instead of raising."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    truncated = '{"command": ["bash","-lc","find /x -type f"]'
    result = parse_tool_call_arguments(truncated, tool_name="shell", context="Anthropic tool invoke")
    assert result == {"command": ["bash", "-lc", "find /x -type f"]}


def test_parse_tool_call_arguments_still_raises_for_unrepairable():
    """parse_tool_call_arguments raises ValueError when repair also fails."""
    from litellm.litellm_core_utils.prompt_templates.tool_call_json_repair import (
        parse_tool_call_arguments,
    )

    with pytest.raises(ValueError, match="Failed to parse tool call arguments for tool 'test_tool") as exc_info:
        parse_tool_call_arguments(
            '{"key": "unterminated',
            tool_name="test_tool",
            context="test context",
        )

    error_msg = str(exc_info.value)
    assert "test_tool" in error_msg
    assert "test context" in error_msg


def test_anthropic_messages_pt_interleave_thinking_with_server_tool_calls():
    """
    Test that thinking blocks are interleaved with server tool calls (web search)
    instead of being prepended all at once.

    When Anthropic returns a response with extended thinking + multiple web searches,
    the content blocks are interleaved:
    [thinking_1, server_tool_use_1, result_1, thinking_2, server_tool_use_2, result_2]

    On round-trip through OpenAI format, thinking_blocks and tool_calls are separate
    fields. anthropic_messages_pt must reconstruct the interleaved order, otherwise
    Anthropic rejects the request because thinking block signatures are position-dependent.

    Fixes: https://github.com/BerriAI/litellm/issues/23047
    """
    messages = [
        {"role": "user", "content": "Search for news about fast.ai and answer.ai"},
        {
            "role": "assistant",
            "content": "Here is what I found.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I need to search for fast.ai news.",
                    "signature": "sig_thinking_1",
                },
                {
                    "type": "thinking",
                    "thinking": "Now I should also search for answer.ai.",
                    "signature": "sig_thinking_2",
                },
            ],
            "tool_calls": [
                {
                    "id": "srvtoolu_01SEARCH1",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "fast.ai news"}',
                    },
                },
                {
                    "id": "srvtoolu_01SEARCH2",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "answer.ai news"}',
                    },
                },
            ],
            "provider_specific_fields": {
                "web_search_results": [
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_01SEARCH1",
                        "content": [
                            {
                                "type": "web_search_result",
                                "url": "https://fast.ai",
                                "title": "fast.ai",
                                "snippet": "fast.ai news",
                            }
                        ],
                    },
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_01SEARCH2",
                        "content": [
                            {
                                "type": "web_search_result",
                                "url": "https://answer.ai",
                                "title": "answer.ai",
                                "snippet": "answer.ai news",
                            }
                        ],
                    },
                ]
            },
        },
        {"role": "user", "content": "Now search for news about solveit"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]

    types = [c.get("type") for c in content]

    assert types == [
        "thinking",
        "server_tool_use",
        "web_search_tool_result",
        "thinking",
        "server_tool_use",
        "web_search_tool_result",
        "text",
    ], f"Expected interleaved order but got: {types}"

    thinking_1 = content[0]
    assert thinking_1["thinking"] == "I need to search for fast.ai news."
    assert thinking_1["signature"] == "sig_thinking_1"

    thinking_2 = content[3]
    assert thinking_2["thinking"] == "Now I should also search for answer.ai."
    assert thinking_2["signature"] == "sig_thinking_2"

    assert content[1]["id"] == "srvtoolu_01SEARCH1"
    assert content[4]["id"] == "srvtoolu_01SEARCH2"

    assert content[2]["tool_use_id"] == "srvtoolu_01SEARCH1"
    assert content[5]["tool_use_id"] == "srvtoolu_01SEARCH2"

    assert content[6]["text"] == "Here is what I found."


def test_anthropic_messages_pt_thinking_blocks_no_server_tools_unchanged():
    """
    Test that the existing behavior is preserved when thinking blocks exist
    but there are no server tool calls (only regular tool_use).

    Thinking blocks should still be prepended first in this case.
    """
    messages = [
        {"role": "user", "content": "What is the weather?"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "I should check the weather.",
                    "signature": "sig_1",
                },
            ],
            "tool_calls": [
                {
                    "id": "toolu_01REG",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "SF"}',
                    },
                },
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "toolu_01REG",
            "content": "72F and sunny",
        },
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]
    types = [c.get("type") for c in content]

    assert types == [
        "thinking",
        "text",
        "tool_use",
    ], f"Expected sequential order but got: {types}"


def test_anthropic_messages_pt_interleave_more_thinking_than_tool_groups():
    """
    Test interleaving when there are more thinking blocks than server tool groups.
    Extra thinking blocks should appear before the text block.
    """
    messages = [
        {"role": "user", "content": "Search for something"},
        {
            "role": "assistant",
            "content": "Found it.",
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "First thought",
                    "signature": "sig_1",
                },
                {
                    "type": "thinking",
                    "thinking": "Second thought",
                    "signature": "sig_2",
                },
                {
                    "type": "thinking",
                    "thinking": "Third thought after search",
                    "signature": "sig_3",
                },
            ],
            "tool_calls": [
                {
                    "id": "srvtoolu_01ONLY",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "something"}',
                    },
                },
            ],
            "provider_specific_fields": {
                "web_search_results": [
                    {
                        "type": "web_search_tool_result",
                        "tool_use_id": "srvtoolu_01ONLY",
                        "content": [
                            {
                                "type": "web_search_result",
                                "url": "https://example.com",
                                "title": "Test",
                                "snippet": "result",
                            }
                        ],
                    },
                ]
            },
        },
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]
    types = [c.get("type") for c in content]

    assert types == [
        "thinking",
        "server_tool_use",
        "web_search_tool_result",
        "thinking",
        "thinking",
        "text",
    ], f"Expected order but got: {types}"


def _paused_web_search_turn(
    thinking_blocks: list[dict[str, str]] | None, content: str | list[dict[str, str]] = "Step 1 is Tokyo."
) -> dict[str, object]:
    assistant_message: Final[dict[str, object]] = {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {
                "id": "srvtoolu_01Done",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "Tokyo sister cities"}'},
            },
            {
                "id": "srvtoolu_02Done",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "Adana sister cities"}'},
            },
            {
                "id": "srvtoolu_01Paused",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "Adelaide sister cities"}'},
            },
        ],
        "provider_specific_fields": {
            "stop_reason": "pause_turn",
            "web_search_results": [
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": tool_use_id,
                    "content": [
                        {"type": "web_search_result", "url": "https://example.com", "title": "City", "snippet": "x"}
                    ],
                }
                for tool_use_id in ("srvtoolu_01Done", "srvtoolu_02Done")
            ],
        },
    }
    if thinking_blocks is None:
        return assistant_message
    return {**assistant_message, "thinking_blocks": thinking_blocks}


_PAUSED_TURN_THINKING_CASES = pytest.mark.parametrize(
    "thinking_blocks",
    [
        None,
        [{"type": "thinking", "thinking": "Search first", "signature": "sig_1"}],
        [
            {"type": "thinking", "thinking": "Search first", "signature": "sig_1"},
            {"type": "thinking", "thinking": "Search again", "signature": "sig_2"},
            {"type": "thinking", "thinking": "Search once more", "signature": "sig_3"},
            {"type": "thinking", "thinking": "Wrap up later", "signature": "sig_4"},
        ],
    ],
    ids=["without_thinking", "fewer_thinking_than_searches", "more_thinking_than_searches"],
)

_PAUSED_TURN_CONTENT_CASES = pytest.mark.parametrize(
    "content",
    [
        "Step 1 is Tokyo.",
        [{"type": "text", "text": "Step 1 is Tokyo."}],
        [
            {"type": "thinking", "thinking": "Search first", "signature": "sig_1"},
            {"type": "text", "text": "Step 1 is Tokyo."},
        ],
    ],
    ids=["string_content", "text_parts", "text_parts_with_inline_thinking"],
)


@_PAUSED_TURN_THINKING_CASES
@_PAUSED_TURN_CONTENT_CASES
def test_anthropic_messages_pt_paused_turn_ends_on_unrun_server_tool_use(thinking_blocks, content):
    """A pause_turn response resent as-is must end on its unrun server_tool_use:
    Anthropic reads a turn ending on text as prefill, which newer models reject,
    and a tool_use without a tool_result is a 400. Its thinking blocks are dropped,
    since chat cannot say where Claude wrote them and Anthropic rejects moved ones."""
    result = anthropic_messages_pt(
        [
            {"role": "user", "content": "Play the sister city chain game."},
            _paused_web_search_turn(thinking_blocks, content),
        ],
        model="claude-sonnet-4-5",
        llm_provider="anthropic",
    )

    replayed = result[-1]["content"]
    assert replayed[-1] == {
        "type": "server_tool_use",
        "id": "srvtoolu_01Paused",
        "name": "web_search",
        "input": {"query": "Adelaide sister cities"},
    }
    assert [block["id"] for block in replayed if block["type"] == "server_tool_use"] == [
        "srvtoolu_01Done",
        "srvtoolu_02Done",
        "srvtoolu_01Paused",
    ]
    assert [block["type"] for block in replayed if block["type"] in ("tool_use", "thinking")] == []
    assert [block.get("tool_use_id") for block in replayed if block["type"] == "web_search_tool_result"] == [
        "srvtoolu_01Done",
        "srvtoolu_02Done",
    ]


@_PAUSED_TURN_THINKING_CASES
@_PAUSED_TURN_CONTENT_CASES
def test_anthropic_messages_pt_paused_turn_before_new_user_message_drops_unrun_search(thinking_blocks, content):
    """A client may answer a paused turn with a new user message instead of resending it.
    Anthropic then rejects a server_tool_use without its result, so the unrun search is dropped."""
    result = anthropic_messages_pt(
        [
            {"role": "user", "content": "Play the sister city chain game."},
            _paused_web_search_turn(thinking_blocks, content),
            {"role": "user", "content": "Please continue."},
        ],
        model="claude-sonnet-4-5",
        llm_provider="anthropic",
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user"]
    replayed = result[1]["content"]
    assert [block["id"] for block in replayed if block["type"] == "server_tool_use"] == [
        "srvtoolu_01Done",
        "srvtoolu_02Done",
    ]
    assert [block["type"] for block in replayed if block["type"] in ("tool_use", "thinking")] == []
    assert [block.get("tool_use_id") for block in replayed if block["type"] == "web_search_tool_result"] == [
        "srvtoolu_01Done",
        "srvtoolu_02Done",
    ]
    assert {"type": "text", "text": "Step 1 is Tokyo."} in replayed


@_PAUSED_TURN_THINKING_CASES
@_PAUSED_TURN_CONTENT_CASES
def test_anthropic_messages_pt_paused_turn_resent_without_search_results_runs_only_its_last_search(
    thinking_blocks, content
):
    paused_turn = _paused_web_search_turn(thinking_blocks, content)
    result = anthropic_messages_pt(
        [
            {"role": "user", "content": "Play the sister city chain game."},
            {key: value for key, value in paused_turn.items() if key != "provider_specific_fields"},
        ],
        model="claude-sonnet-4-5",
        llm_provider="anthropic",
    )

    replayed = result[-1]["content"]
    assert [block["id"] for block in replayed if block["type"] in ("server_tool_use", "tool_use")] == [
        "srvtoolu_01Paused"
    ]
    assert replayed[-1] == {
        "type": "server_tool_use",
        "id": "srvtoolu_01Paused",
        "name": "web_search",
        "input": {"query": "Adelaide sister cities"},
    }
    assert [block["type"] for block in replayed if block["type"] == "thinking"] == []


_CODE_EXECUTION_CALLER: Final = {"type": "code_execution_20250825", "tool_id": "srvtoolu_01Code"}
_RUN_CODE_THINKING: Final = ({"type": "thinking", "thinking": "Run code for the weather", "signature": "sig_1"},)
_PROGRAMMATIC_THINKING_CASES: Final = pytest.mark.parametrize(
    "thinking_blocks", [(), _RUN_CODE_THINKING], ids=["without_thinking", "with_thinking"]
)


def _code_execution_call(tool_id: str, code: str) -> dict[str, object]:
    return {
        "id": tool_id,
        "type": "function",
        "function": {"name": "code_execution", "arguments": json.dumps({"code": code})},
    }


def _weather_call(tool_id: str, city: str, caller: Mapping[str, object] | None) -> dict[str, object]:
    call: Final = {
        "id": tool_id,
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
    }
    return call if caller is None else {**call, "caller": caller}


def _server_tool_use(tool_id: str, code: str) -> dict[str, object]:
    return {"type": "server_tool_use", "id": tool_id, "name": "code_execution", "input": {"code": code}}


def _tool_use(tool_id: str, city: str, caller: Mapping[str, object] | None) -> dict[str, object]:
    block: Final = {"type": "tool_use", "id": tool_id, "name": "get_weather", "input": {"city": city}}
    return block if caller is None else {**block, "caller": caller}


def _programmatic_turn(
    tool_calls: Sequence[Mapping[str, object]],
    server_tool_calls: Sequence[Mapping[str, object]],
    thinking_blocks: Sequence[Mapping[str, object]],
    content: object = None,
    tool_results: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    turn: Final = {
        "role": "assistant",
        "content": content,
        "tool_calls": list(tool_calls),
        "provider_specific_fields": {
            "server_tool_calls": list(server_tool_calls),
            "container": {"id": "container_01"},
            **({"tool_results": list(tool_results)} if tool_results else {}),
        },
    }
    return {**turn, "thinking_blocks": list(thinking_blocks)} if thinking_blocks else turn


def _tool_blocks(content: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    return [block for block in content if block["type"] in ("server_tool_use", "tool_use")]


@_PROGRAMMATIC_THINKING_CASES
@pytest.mark.parametrize(
    "content",
    [None, "", "Let me check.", [{"type": "text", "text": "Let me check."}]],
    ids=["none", "empty", "text", "text_parts"],
)
def test_anthropic_messages_pt_replays_a_programmatic_tool_call_after_the_code_execution_that_called_it(
    thinking_blocks: Sequence[Mapping[str, object]], content: object
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            _programmatic_turn(
                [_weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)],
                [_code_execution_call("srvtoolu_01Code", "get_weather('Paris')")],
                thinking_blocks,
                content,
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert _tool_blocks(result[1]["content"]) == [
        _server_tool_use("srvtoolu_01Code", "get_weather('Paris')"),
        _tool_use("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER),
    ]


def test_anthropic_messages_pt_replays_the_response_message_of_a_programmatic_tool_call_passed_back_whole() -> None:
    response_message: Final = litellm.Message(
        content=None,
        tool_calls=[_weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)],
        thinking_blocks=list(_RUN_CODE_THINKING),
        provider_specific_fields={
            "server_tool_calls": [_code_execution_call("srvtoolu_01Code", "get_weather('Paris')")],
            "container": {"id": "container_01"},
        },
    )

    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            response_message,
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert result[1]["content"] == [
        *_RUN_CODE_THINKING,
        _server_tool_use("srvtoolu_01Code", "get_weather('Paris')"),
        _tool_use("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER),
    ]


@_PROGRAMMATIC_THINKING_CASES
@pytest.mark.parametrize("caller_type", ["code_execution_20250825", "code_execution_20260120"])
def test_anthropic_messages_pt_gives_every_tool_call_of_one_code_execution_its_caller(
    thinking_blocks: Sequence[Mapping[str, object]], caller_type: str
) -> None:
    caller: Final = {"type": caller_type, "tool_id": "srvtoolu_01Code"}

    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Compare the weather in Paris and Rome."},
            _programmatic_turn(
                [_weather_call("toolu_01Paris", "Paris", caller), _weather_call("toolu_02Rome", "Rome", caller)],
                [_code_execution_call("srvtoolu_01Code", "compare('Paris', 'Rome')")],
                thinking_blocks,
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            {"role": "tool", "tool_call_id": "toolu_02Rome", "content": "rainy"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert _tool_blocks(result[1]["content"]) == [
        _server_tool_use("srvtoolu_01Code", "compare('Paris', 'Rome')"),
        _tool_use("toolu_01Paris", "Paris", caller),
        _tool_use("toolu_02Rome", "Rome", caller),
    ]


def test_anthropic_messages_pt_keeps_the_caller_on_a_later_turn_of_a_code_execution_still_running() -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Compare the weather in Paris and Rome."},
            _programmatic_turn(
                [_weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)],
                [_code_execution_call("srvtoolu_01Code", "compare('Paris', 'Rome')")],
                _RUN_CODE_THINKING,
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_weather_call("toolu_02Rome", "Rome", _CODE_EXECUTION_CALLER)],
            },
            {"role": "tool", "tool_call_id": "toolu_02Rome", "content": "rainy"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert [message["role"] for message in result] == ["user", "assistant", "user", "assistant", "user"]
    assert result[3]["content"] == [_tool_use("toolu_02Rome", "Rome", _CODE_EXECUTION_CALLER)]


_FINISHED_CODE_RESULT: Final = {
    "type": "code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Done",
    "content": {"type": "code_execution_result", "stdout": "3\n", "stderr": "", "return_code": 0, "content": []},
}
_NEXT_CODE_CALLER: Final = {"type": "code_execution_20250825", "tool_id": "srvtoolu_02Code"}
_FIRST_CODE_THINKING: Final = {"type": "thinking", "thinking": "Add first", "signature": "sig_1"}
_NEXT_CODE_THINKING: Final = {"type": "thinking", "thinking": "Now check the weather", "signature": "sig_2"}


@pytest.mark.parametrize(
    ("thinking_blocks", "expected_thinking_before"),
    [((), ((), ())), ((_FIRST_CODE_THINKING, _NEXT_CODE_THINKING), ((_FIRST_CODE_THINKING,), (_NEXT_CODE_THINKING,)))],
    ids=["without_thinking", "with_thinking"],
)
def test_anthropic_messages_pt_replays_a_finished_code_execution_before_the_next_one_and_its_tool_call(
    thinking_blocks: Sequence[Mapping[str, object]],
    expected_thinking_before: tuple[Sequence[Mapping[str, object]], Sequence[Mapping[str, object]]],
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Add 1 and 2, then check the weather in Paris."},
            _programmatic_turn(
                [_weather_call("toolu_01Paris", "Paris", _NEXT_CODE_CALLER)],
                [
                    _code_execution_call("srvtoolu_01Done", "print(1 + 2)"),
                    _code_execution_call("srvtoolu_02Code", "get_weather('Paris')"),
                ],
                thinking_blocks,
                tool_results=[_FINISHED_CODE_RESULT],
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    first_thinking, next_thinking = expected_thinking_before
    assert result[1]["content"] == [
        *first_thinking,
        _server_tool_use("srvtoolu_01Done", "print(1 + 2)"),
        _FINISHED_CODE_RESULT,
        *next_thinking,
        _server_tool_use("srvtoolu_02Code", "get_weather('Paris')"),
        _tool_use("toolu_01Paris", "Paris", _NEXT_CODE_CALLER),
    ]


@_PROGRAMMATIC_THINKING_CASES
@pytest.mark.parametrize("direct_caller", [None, {"type": "direct"}], ids=["no_caller", "direct_caller"])
def test_anthropic_messages_pt_sends_a_direct_tool_call_without_a_caller_next_to_a_programmatic_one(
    thinking_blocks: Sequence[Mapping[str, object]], direct_caller: Mapping[str, object] | None
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Check the weather in Paris and Rome."},
            _programmatic_turn(
                [
                    _weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER),
                    _weather_call("toolu_02Rome", "Rome", direct_caller),
                ],
                [_code_execution_call("srvtoolu_01Code", "get_weather('Paris')")],
                thinking_blocks,
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            {"role": "tool", "tool_call_id": "toolu_02Rome", "content": "rainy"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert _tool_blocks(result[1]["content"]) == [
        _server_tool_use("srvtoolu_01Code", "get_weather('Paris')"),
        _tool_use("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER),
        _tool_use("toolu_02Rome", "Rome", None),
    ]


@pytest.mark.parametrize(
    "cache_control", [None, {"type": "ephemeral"}], ids=["without_cache_control", "with_cache_control"]
)
def test_anthropic_messages_pt_drops_a_caller_whose_code_execution_the_request_does_not_carry(
    cache_control: Mapping[str, object] | None,
) -> None:
    tool_call: Final = _weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)

    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "Checking Paris.",
                "tool_calls": [tool_call if cache_control is None else {**tool_call, "cache_control": cache_control}],
            },
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    tool_use: Final = _tool_use("toolu_01Paris", "Paris", None)
    assert result[1]["content"] == [
        {"type": "text", "text": "Checking Paris."},
        tool_use if cache_control is None else {**tool_use, "cache_control": cache_control},
    ]


_CODE_RESULT: Final = {
    "type": "code_execution_tool_result",
    "tool_use_id": "srvtoolu_01Code",
    "content": {"type": "code_execution_result", "stdout": "sunny\n", "stderr": "", "return_code": 0, "content": []},
}
_ANSWER_THINKING: Final = {"type": "thinking", "thinking": "Paris is sunny", "signature": "sig_2"}


def _paris_code_turn() -> dict[str, object]:
    return _programmatic_turn(
        [_weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)],
        [_code_execution_call("srvtoolu_01Code", "print(get_weather('Paris'))")],
        (),
    )


def _answer_turn(thinking_blocks: Sequence[Mapping[str, object]]) -> dict[str, object]:
    turn: Final = {
        "role": "assistant",
        "content": "Paris is sunny.",
        "provider_specific_fields": {"tool_results": [_CODE_RESULT], "container": {"id": "container_01"}},
    }
    return {**turn, "thinking_blocks": list(thinking_blocks)} if thinking_blocks else turn


@pytest.mark.parametrize("thinking_blocks", [(), (_ANSWER_THINKING,)], ids=["without_thinking", "with_thinking"])
def test_anthropic_messages_pt_replays_a_code_execution_result_on_the_answer_that_came_after_its_tool_call(
    thinking_blocks: Sequence[Mapping[str, object]],
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            _paris_code_turn(),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            _answer_turn(thinking_blocks),
            {"role": "user", "content": "Thanks. And tomorrow?"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert result[3]["content"] == [_CODE_RESULT, *thinking_blocks, {"type": "text", "text": "Paris is sunny."}]


@_PROGRAMMATIC_THINKING_CASES
def test_anthropic_messages_pt_replays_a_code_execution_result_before_the_next_code_execution(
    thinking_blocks: Sequence[Mapping[str, object]],
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Check the weather in Paris, then in Rome."},
            _paris_code_turn(),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            _programmatic_turn(
                [_weather_call("toolu_02Rome", "Rome", _NEXT_CODE_CALLER)],
                [_code_execution_call("srvtoolu_02Code", "print(get_weather('Rome'))")],
                thinking_blocks,
                tool_results=[_CODE_RESULT],
            ),
            {"role": "tool", "tool_call_id": "toolu_02Rome", "content": "rainy"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert result[3]["content"] == [
        _CODE_RESULT,
        *thinking_blocks,
        _server_tool_use("srvtoolu_02Code", "print(get_weather('Rome'))"),
        _tool_use("toolu_02Rome", "Rome", _NEXT_CODE_CALLER),
    ]


@pytest.mark.parametrize(
    ("earlier_turns", "expected_results"),
    [
        (
            [
                _paris_code_turn(),
                {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
                _answer_turn(()),
            ],
            [_CODE_RESULT],
        ),
        (
            [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [_weather_call("toolu_01Paris", "Paris", _CODE_EXECUTION_CALLER)],
                },
                {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            ],
            [],
        ),
    ],
    ids=["result_already_replayed", "code_execution_not_in_request"],
)
def test_anthropic_messages_pt_replays_a_code_execution_result_only_once_and_only_after_its_call(
    earlier_turns: Sequence[Mapping[str, object]], expected_results: Sequence[Mapping[str, object]]
) -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            *earlier_turns,
            {"role": "user", "content": "Thanks."},
            _answer_turn(()),
            {"role": "user", "content": "And tomorrow?"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assistant_blocks: Final = [block for message in result[:-1] for block in message["content"]]
    assert [block for block in assistant_blocks if block["type"] == "code_execution_tool_result"] == expected_results
    assert result[-2]["content"] == [{"type": "text", "text": "Paris is sunny."}]


def test_anthropic_messages_pt_sends_a_code_execution_result_once_when_the_answer_content_already_holds_it() -> None:
    answer_text: Final = {"type": "text", "text": "Paris is sunny."}
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            _paris_code_turn(),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
            {**_answer_turn(()), "content": [_CODE_RESULT, answer_text]},
            {"role": "user", "content": "Thanks. And tomorrow?"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert result[3]["content"] == [_CODE_RESULT, answer_text]


def _chained_code_result(code_run: int) -> dict[str, object]:
    return {**_CODE_RESULT, "tool_use_id": f"srvtoolu_{code_run:05d}"}


def _chained_code_turns(code_run: int) -> tuple[dict[str, object], dict[str, object]]:
    caller: Final = {"type": "code_execution_20260120", "tool_id": f"srvtoolu_{code_run:05d}"}
    return (
        _programmatic_turn(
            [_weather_call(f"toolu_{code_run:05d}", "Paris", caller)],
            [_code_execution_call(f"srvtoolu_{code_run:05d}", "print(get_weather('Paris'))")],
            (),
            tool_results=[_chained_code_result(code_run - 1)] if code_run else (),
        ),
        {"role": "tool", "tool_call_id": f"toolu_{code_run:05d}", "content": "sunny"},
    )


def test_anthropic_messages_pt_replays_each_result_of_a_chain_of_code_executions_once_and_in_order() -> None:
    code_runs: Final = 5
    messages: Final = [
        {"role": "user", "content": "Check the weather in Paris every hour."},
        *chain.from_iterable(map(_chained_code_turns, range(code_runs))),
    ]

    result: Final = anthropic_messages_pt(messages, model="claude-sonnet-5-5", llm_provider="anthropic")

    assert [block for block in result[-2]["content"] if block["type"] == "code_execution_tool_result"] == [
        _chained_code_result(code_runs - 2)
    ]
    blocks: Final = chain.from_iterable(message["content"] for message in result)
    assert [block["tool_use_id"] for block in blocks if block["type"] == "code_execution_tool_result"] == [
        f"srvtoolu_{code_run:05d}" for code_run in range(code_runs - 1)
    ]


def test_anthropic_messages_pt_leaves_a_server_tool_use_with_a_list_id_for_the_provider_to_reject() -> None:
    list_id_call: Final = {"type": "server_tool_use", "id": ["srvtoolu_01Code"], "name": "code_execution", "input": {}}
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {"role": "assistant", "content": [list_id_call]},
            {"role": "user", "content": "Thanks."},
            _answer_turn(()),
            {"role": "user", "content": "And tomorrow?"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert [result[1]["content"], result[3]["content"]] == [
        [list_id_call],
        [{"type": "text", "text": "Paris is sunny."}],
    ]


def test_anthropic_messages_pt_gives_each_tool_use_split_from_concatenated_arguments_the_caller() -> None:
    result: Final = anthropic_messages_pt(
        [
            {"role": "user", "content": "Compare the weather in Paris and Rome."},
            _programmatic_turn(
                [
                    {
                        "id": "toolu_01Paris",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}{"city": "Rome"}'},
                        "caller": _CODE_EXECUTION_CALLER,
                    }
                ],
                [_code_execution_call("srvtoolu_01Code", "compare('Paris', 'Rome')")],
                (),
            ),
            {"role": "tool", "tool_call_id": "toolu_01Paris", "content": "sunny"},
        ],
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    tool_uses: Final = [block for block in result[1]["content"] if block["type"] == "tool_use"]
    assert [(block["input"], block.get("caller")) for block in tool_uses] == [
        ({"city": "Paris"}, _CODE_EXECUTION_CALLER),
        ({"city": "Rome"}, _CODE_EXECUTION_CALLER),
    ]


def test_anthropic_messages_pt_list_content_with_thinking_preserves_order():
    """
    Test that when assistant content is already a list containing interleaved
    thinking blocks and server tool blocks, the thinking_blocks from
    provider_specific_fields are NOT duplicated/prepended.

    This covers the gap identified by Greptile where list-content messages
    bypass INTERLEAVED MODE and fall into SEQUENTIAL MODE, which previously
    would prepend all thinking_blocks again, causing duplication and
    breaking Anthropic's position-dependent signature verification.

    Fixes: https://github.com/BerriAI/litellm/issues/23047
    """
    messages = [
        {"role": "user", "content": "Search for AI news"},
        {
            "role": "assistant",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "Let me search for AI news.",
                    "signature": "sig_1",
                },
                {
                    "type": "server_tool_use",
                    "id": "srvtoolu_01SEARCH1",
                    "name": "web_search",
                    "input": {"query": "AI news"},
                },
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_01SEARCH1",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://example.com",
                            "title": "AI News",
                            "snippet": "Latest AI news",
                        }
                    ],
                },
                {
                    "type": "thinking",
                    "thinking": "Now let me summarize.",
                    "signature": "sig_2",
                },
                {
                    "type": "text",
                    "text": "Here is the AI news summary.",
                },
            ],
            "thinking_blocks": [
                {
                    "type": "thinking",
                    "thinking": "Let me search for AI news.",
                    "signature": "sig_1",
                },
                {
                    "type": "thinking",
                    "thinking": "Now let me summarize.",
                    "signature": "sig_2",
                },
            ],
        },
        {"role": "user", "content": "Tell me more"},
    ]

    result = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    assistant_msg = next(m for m in result if m["role"] == "assistant")
    content = assistant_msg["content"]
    types = [c.get("type") for c in content]

    assert types == [
        "thinking",
        "server_tool_use",
        "web_search_tool_result",
        "thinking",
        "text",
    ], f"Expected preserved list order without duplicate thinking blocks, but got: {types}"

    thinking_count = sum(1 for t in types if t == "thinking")
    assert thinking_count == 2, f"Expected 2 thinking blocks, got {thinking_count} (duplication detected)"

    assert content[0]["signature"] == "sig_1"
    assert content[3]["signature"] == "sig_2"


def test_get_tool_calls_from_response_chat_completions():
    response = MagicMock()
    response.output = None
    response.content = None
    tool_call = MagicMock()
    tool_call.id = "call_abc"
    tool_call.function.name = "my_tool"
    tool_call.function.arguments = '{"x": 1}'
    response.choices = [MagicMock(message=MagicMock(tool_calls=[tool_call]))]

    result = get_tool_calls_from_response(response)

    assert result == [{"id": "call_abc", "name": "my_tool", "arguments": {"x": 1}}]


def test_get_tool_calls_from_response_responses_api():
    response = MagicMock()
    response.choices = None
    response.content = None
    response.output = [
        {
            "type": "function_call",
            "id": "fc_1",
            "call_id": "call_1",
            "name": "my_tool",
            "arguments": '{"x": 2}',
        }
    ]

    result = get_tool_calls_from_response(response)

    assert result == [{"id": "call_1", "name": "my_tool", "arguments": {"x": 2}}]


def test_get_tool_calls_from_response_anthropic_messages():
    response = MagicMock()
    response.choices = None
    response.output = None
    response.content = [
        {"type": "tool_use", "id": "toolu_1", "name": "my_tool", "input": {"x": 3}},
    ]

    result = get_tool_calls_from_response(response)

    assert result == [{"id": "toolu_1", "name": "my_tool", "arguments": {"x": 3}}]


def test_get_tool_calls_from_response_anthropic_messages_plain_dict():

    response = {
        "content": [
            {"type": "tool_use", "id": "toolu_1", "name": "my_tool", "input": {"x": 3}},
        ]
    }

    result = get_tool_calls_from_response(response)

    assert result == [{"id": "toolu_1", "name": "my_tool", "arguments": {"x": 3}}]


def test_get_tool_calls_from_response_no_tool_calls():
    response = MagicMock()
    response.choices = None
    response.output = None
    response.content = None

    assert get_tool_calls_from_response(response) == []


def test_has_tool_with_name_openai_function_shape():
    tools = [{"type": "function", "function": {"name": "my_tool"}}]
    assert has_tool_with_name(tools, "my_tool")
    assert not has_tool_with_name(tools, "other_tool")


def test_has_tool_with_name_anthropic_custom_shape():
    tools = [{"type": "custom", "name": "my_tool", "input_schema": {}}]
    assert has_tool_with_name(tools, "my_tool")
    assert not has_tool_with_name(tools, "other_tool")


def test_has_tool_with_name_anthropic_shape_without_type_field():

    tools = [{"name": "my_tool", "input_schema": {}}]
    assert has_tool_with_name(tools, "my_tool")
    assert not has_tool_with_name(tools, "other_tool")


def test_has_tool_with_name_not_a_list():
    assert not has_tool_with_name(None, "my_tool")
    assert not has_tool_with_name("not a list", "my_tool")


def test_completion_bedrock_invalid_role_exception(monkeypatch):
    """
    Test if litellm raises a BadRequestError for an invalid role on Bedrock
    """
    monkeypatch.setattr(litellm, "set_verbose", True)
    with pytest.raises(litellm.BadRequestError) as exc_info:
        litellm.completion(
            model="bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
            messages=[{"role": "very-bad-role", "content": "hello"}],
        )

    assert (
        str(exc_info.value)
        == "litellm.BadRequestError: Invalid Message passed in {'role': 'very-bad-role', 'content': 'hello'}"
    )


def test_anthropic_messages_pt_drops_replayed_tool_search_call_without_its_result():
    messages: Final = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "srvtoolu_01Search",
                    "type": "function",
                    "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
                },
                {
                    "id": "toolu_01Weather",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C and cloudy"},
        {"role": "user", "content": "And tomorrow?"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-5-5", llm_provider="anthropic")

    assert [(block["type"], block["id"]) for block in result[1]["content"]] == [("tool_use", "toolu_01Weather")]
    assert [block["tool_use_id"] for block in result[2]["content"] if block["type"] == "tool_result"] == [
        "toolu_01Weather"
    ]


def test_anthropic_messages_pt_keeps_a_replayed_tool_search_call_the_caller_answered():
    messages: Final = [
        {"role": "user", "content": "What is the weather in Paris?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "srvtoolu_01Search",
                    "type": "function",
                    "function": {"name": "tool_search_tool_regex", "arguments": '{"pattern": "weather"}'},
                },
                {
                    "id": "toolu_01Weather",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "srvtoolu_01Search", "content": '[{"name": "get_weather"}]'},
        {"role": "tool", "tool_call_id": "toolu_01Weather", "content": "18C and cloudy"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-sonnet-5-5", llm_provider="anthropic")

    assert [(block["type"], block["id"]) for block in result[1]["content"]] == [
        ("tool_use", "srvtoolu_01Search"),
        ("tool_use", "toolu_01Weather"),
    ]
    assert [block["tool_use_id"] for block in result[2]["content"] if block["type"] == "tool_result"] == [
        "srvtoolu_01Search",
        "toolu_01Weather",
    ]


def _merged_assistant_run_seconds(run_length: int) -> float:
    messages: Final = [
        {"role": "user", "content": "Plan the trip"},
        *({"role": "assistant", "content": "Working on it", "tool_calls": []} for _ in range(run_length)),
        {"role": "user", "content": "Go on"},
    ]
    started: Final = time.perf_counter()
    anthropic_messages_pt(messages=messages, model="claude-sonnet-5-5", llm_provider="anthropic")
    return time.perf_counter() - started


def test_anthropic_messages_pt_merges_a_long_assistant_run_in_linear_time():
    _merged_assistant_run_seconds(1000)
    _merged_assistant_run_seconds(4000)
    growth: Final = min(_merged_assistant_run_seconds(4000) / _merged_assistant_run_seconds(1000) for _ in range(5))

    assert growth < 8.0, f"cost grew {growth:.1f}x for 4x the assistant run"


TEMPLATE_MODEL = "partial-template-model"
TEMPLATE_ROLES = {"user": {"pre_message": "[INST] ", "post_message": " [/INST]"}}
TEMPLATE_MESSAGES = [{"role": "user", "content": "hi"}]
TEMPLATE_RENDERED_MESSAGES = "[INST] hi [/INST]"
TEMPLATE_BARE_MESSAGES = "hi"

TEMPLATE_RESPONSE_SCHEMA = {"type": "object"}
TEMPLATE_RENDERED_SCHEMA = f"[INST] {TEMPLATE_RESPONSE_SCHEMA} [/INST]"
TEMPLATE_BARE_SCHEMA = str(TEMPLATE_RESPONSE_SCHEMA)

TEMPLATE_INITIAL = "<start>"
TEMPLATE_FINAL = "<end>"

PARTIAL_TEMPLATE = {"roles": TEMPLATE_ROLES}
FULL_TEMPLATE = {
    "roles": TEMPLATE_ROLES,
    "initial_prompt_value": TEMPLATE_INITIAL,
    "final_prompt_value": TEMPLATE_FINAL,
}
ROLELESS_TEMPLATE = {"initial_prompt_value": TEMPLATE_INITIAL, "final_prompt_value": TEMPLATE_FINAL}


class _PromptCaptured(Exception):
    def __init__(self, prompt):
        super().__init__(prompt)
        self.prompt = prompt


class _CapturingLogging:
    def pre_call(self, input, api_key, additional_args=None, **kwargs):
        raise _PromptCaptured(input)

    def post_call(self, *args, **kwargs):
        pass


def _captured_prompt(call):
    with pytest.raises(_PromptCaptured) as excinfo:
        call()
    return excinfo.value.prompt


def _stub_vllm_import(monkeypatch):
    class _SamplingParams:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class _LLM:
        def __init__(self, model):
            self.model = model

        def generate(self, prompts, sampling_params):
            raise _PromptCaptured(prompts)

    stub = types.ModuleType("vllm")
    stub.LLM = _LLM
    stub.SamplingParams = _SamplingParams

    monkeypatch.setitem(sys.modules, "vllm", stub)
    monkeypatch.setattr(vllm_handler, "llm", None)


def _render_ollama(template, monkeypatch, messages=TEMPLATE_MESSAGES):
    request = OllamaConfig().transform_request(
        model=TEMPLATE_MODEL,
        messages=messages,
        optional_params={},
        litellm_params={"custom_prompt_dict": {TEMPLATE_MODEL: template}},
        headers={},
    )
    return request["prompt"]


def _render_predibase(template, monkeypatch):
    request = PredibaseConfig().transform_request(
        model=TEMPLATE_MODEL,
        messages=TEMPLATE_MESSAGES,
        optional_params={},
        litellm_params={"custom_prompt_dict": {TEMPLATE_MODEL: template}},
        headers={},
    )
    return request["inputs"]


def _render_anthropic_text(template, monkeypatch):
    monkeypatch.setattr(litellm, "custom_prompt_dict", {TEMPLATE_MODEL: template})
    return AnthropicTextConfig()._get_anthropic_text_prompt_from_messages(
        messages=TEMPLATE_MESSAGES, model=TEMPLATE_MODEL
    )


def _render_response_schema_prompt(template, monkeypatch):
    monkeypatch.setattr(litellm, "custom_prompt_dict", {f"{TEMPLATE_MODEL}/response_schema_prompt": template})
    return response_schema_prompt(
        model=TEMPLATE_MODEL, response_schema=TEMPLATE_RESPONSE_SCHEMA, llm_provider="vertex_ai"
    )


def _render_petals(template, monkeypatch):
    monkeypatch.setattr(litellm, "custom_prompt_dict", {TEMPLATE_MODEL: template})
    return _captured_prompt(
        lambda: petals_handler.completion(
            model=TEMPLATE_MODEL,
            messages=TEMPLATE_MESSAGES,
            api_base="http://petals.invalid",
            model_response=ModelResponse(),
            print_verbose=lambda *args, **kwargs: None,
            encoding=None,
            logging_obj=_CapturingLogging(),
            optional_params={},
        )
    )


def _render_codestral(template, monkeypatch):
    return _captured_prompt(
        lambda: CodestralTextCompletion().completion(
            model=TEMPLATE_MODEL,
            messages=TEMPLATE_MESSAGES,
            api_base="http://codestral.invalid",
            custom_prompt_dict={TEMPLATE_MODEL: template},
            model_response=TextCompletionResponse(),
            print_verbose=lambda *args, **kwargs: None,
            encoding=None,
            api_key="sk-not-used",
            logging_obj=_CapturingLogging(),
            optional_params={},
            timeout=1.0,
        )
    )


def _render_vllm_completion(template, monkeypatch):
    _stub_vllm_import(monkeypatch)
    return _captured_prompt(
        lambda: vllm_handler.completion(
            model=TEMPLATE_MODEL,
            messages=TEMPLATE_MESSAGES,
            model_response=ModelResponse(),
            print_verbose=lambda *args, **kwargs: None,
            encoding=None,
            logging_obj=_CapturingLogging(),
            optional_params={},
            custom_prompt_dict={TEMPLATE_MODEL: template},
        )
    )


def _render_vllm_batch(template, monkeypatch):
    _stub_vllm_import(monkeypatch)
    prompts = _captured_prompt(
        lambda: vllm_handler.batch_completions(
            model=TEMPLATE_MODEL,
            messages=[TEMPLATE_MESSAGES],
            optional_params={},
            custom_prompt_dict={TEMPLATE_MODEL: template},
        )
    )
    assert len(prompts) == 1
    return prompts[0]


def _render_bedrock_invoke(template, monkeypatch):
    prompt, _ = AmazonInvokeConfig().convert_messages_to_prompt(
        model=TEMPLATE_MODEL, messages=TEMPLATE_MESSAGES, provider="meta", custom_prompt_dict={TEMPLATE_MODEL: template}
    )
    return prompt


def _render_sagemaker(template, monkeypatch):
    return SagemakerConfig()._transform_prompt(
        model=TEMPLATE_MODEL,
        messages=TEMPLATE_MESSAGES,
        custom_prompt_dict={TEMPLATE_MODEL: template},
        hf_model_name=None,
    )


def _render_watsonx(template, monkeypatch):
    return _convert_watsonx_messages_core(
        model=TEMPLATE_MODEL,
        messages=TEMPLATE_MESSAGES,
        provider="ibm",
        custom_prompt_dict={TEMPLATE_MODEL: template},
        apply_template_fn=None,
    )


TEMPLATE_CALL_SITES = [
    pytest.param(_render_ollama, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="ollama"),
    pytest.param(_render_petals, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="petals"),
    pytest.param(_render_vllm_completion, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="vllm-completion"),
    pytest.param(_render_vllm_batch, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="vllm-batch-completions"),
    pytest.param(_render_predibase, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="predibase"),
    pytest.param(_render_codestral, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="codestral"),
    pytest.param(_render_anthropic_text, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="anthropic-text"),
    pytest.param(
        _render_response_schema_prompt, TEMPLATE_RENDERED_SCHEMA, TEMPLATE_BARE_SCHEMA, id="response-schema-prompt"
    ),
    pytest.param(_render_bedrock_invoke, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="bedrock-invoke"),
    pytest.param(_render_sagemaker, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="sagemaker"),
    pytest.param(_render_watsonx, TEMPLATE_RENDERED_MESSAGES, TEMPLATE_BARE_MESSAGES, id="watsonx"),
]


@pytest.mark.parametrize(("render", "rendered_body", "bare_body"), TEMPLATE_CALL_SITES)
def test_template_without_the_optional_prompt_values_renders(render, rendered_body, bare_body, monkeypatch):
    assert render(PARTIAL_TEMPLATE, monkeypatch) == rendered_body


@pytest.mark.parametrize(("render", "rendered_body", "bare_body"), TEMPLATE_CALL_SITES)
def test_template_with_the_optional_prompt_values_still_applies_them(render, rendered_body, bare_body, monkeypatch):
    assert render(FULL_TEMPLATE, monkeypatch) == TEMPLATE_INITIAL + rendered_body + TEMPLATE_FINAL


@pytest.mark.parametrize(("render", "rendered_body", "bare_body"), TEMPLATE_CALL_SITES)
def test_template_without_roles_renders_messages_unwrapped(render, rendered_body, bare_body, monkeypatch):
    assert render(ROLELESS_TEMPLATE, monkeypatch) == TEMPLATE_INITIAL + bare_body + TEMPLATE_FINAL


def test_template_wraps_only_the_roles_it_defines_across_a_conversation(monkeypatch):
    messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "sky colour?"},
    ]

    rendered = _render_ollama(FULL_TEMPLATE, monkeypatch, messages=messages)

    assert rendered == "<start>Be terse.[INST] hi [/INST]hello[INST] sky colour? [/INST]<end>"


@pytest.mark.parametrize(
    "template",
    [
        pytest.param({"roles": {**TEMPLATE_ROLES, "tool": None}}, id="null-role-entry"),
        pytest.param({"roles": {"user": {**TEMPLATE_ROLES["user"], "priority": 1}}}, id="extra-role-key"),
        pytest.param({"roles": {**TEMPLATE_ROLES, "tool": {"pre_message": 5}}}, id="unused-role-wrong-type"),
        pytest.param({"roles": {**TEMPLATE_ROLES, 1: {"pre_message": "x"}}}, id="unused-non-string-role"),
        pytest.param(
            {"roles": TEMPLATE_ROLES, "initial_prompt_value": None, "bos_token": 7}, id="null-and-unread-keys"
        ),
    ],
)
def test_template_shapes_main_rendered_keep_rendering(template, monkeypatch):
    assert _render_ollama(template, monkeypatch) == TEMPLATE_RENDERED_MESSAGES


@pytest.mark.parametrize(
    "template",
    [
        pytest.param({"roles": {"user": "[INST]"}}, id="string-role-entry"),
        pytest.param({"roles": {"user": ["[INST]"]}}, id="list-role-entry"),
        pytest.param({"roles": ["user"]}, id="list-roles"),
        pytest.param({"roles": '{"user": {"pre_message": "[INST]"}}'}, id="json-string-roles"),
    ],
)
def test_roles_that_are_not_a_mapping_render_unwrapped_with_a_warning(template, monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        rendered = _render_ollama({**template, "final_prompt_value": TEMPLATE_FINAL}, monkeypatch)

    assert rendered == TEMPLATE_BARE_MESSAGES + TEMPLATE_FINAL
    assert "not a mapping" in caplog.text


def test_null_role_entry_renders_that_role_unwrapped_without_a_warning(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger="LiteLLM"):
        rendered = _render_ollama({"roles": {"user": None}}, monkeypatch)

    assert rendered == TEMPLATE_BARE_MESSAGES
    assert "not a mapping" not in caplog.text


@pytest.mark.parametrize(
    ("template", "field"),
    [
        pytest.param({"initial_prompt_value": 5}, "initial_prompt_value", id="initial-prompt-value"),
        pytest.param({"final_prompt_value": ["x"]}, "final_prompt_value", id="final-prompt-value"),
        pytest.param({"roles": {"user": {"pre_message": 5}}}, "roles.user.pre_message", id="pre-message"),
    ],
)
def test_wrong_type_template_field_fails_as_a_server_error_naming_it(template, field):
    with pytest.raises(litellm.APIConnectionError) as excinfo:
        litellm.completion(
            model=f"ollama/{TEMPLATE_MODEL}",
            messages=TEMPLATE_MESSAGES,
            api_base="http://ollama.invalid",
            **template,
        )

    assert excinfo.value.status_code == 500
    assert f"{field}: Input should be a valid string" in excinfo.value.message


@pytest.mark.parametrize(
    "template",
    [
        pytest.param({"bos_token": "<s>"}, id="bos-token-only"),
        pytest.param({"eos_token": "</s>"}, id="eos-token-only"),
        pytest.param({"roles": '{"user": {"pre_message": "[INST]"}}'}, id="json-string-roles-only"),
    ],
)
def test_template_that_sets_nothing_the_prompt_uses_fails_as_a_server_error(template):
    with pytest.raises(litellm.APIConnectionError) as excinfo:
        litellm.completion(
            model=f"ollama/{TEMPLATE_MODEL}",
            messages=TEMPLATE_MESSAGES,
            api_base="http://ollama.invalid",
            **template,
        )

    assert excinfo.value.status_code == 500
    assert "is invalid: it sets none of roles, initial_prompt_value, or final_prompt_value" in excinfo.value.message


def test_wrong_type_template_field_in_requests_leaves_the_deployments_in_rotation():
    router = litellm.Router(
        model_list=[
            {
                "model_name": "template-group",
                "litellm_params": {"model": f"ollama/{TEMPLATE_MODEL}", "api_base": "http://ollama.invalid"},
            }
            for _ in range(2)
        ],
        num_retries=0,
        allowed_fails=0,
    )

    for _ in range(2):
        with pytest.raises(litellm.APIConnectionError):
            router.completion(model="template-group", messages=TEMPLATE_MESSAGES, initial_prompt_value=5)
    response = router.completion(model="template-group", messages=TEMPLATE_MESSAGES, mock_response="Blue")

    assert response.choices[0].message.content == "Blue"


def _history_with_concatenated_tool_arguments(
    *payloads: dict[str, object], sibling_id: str = "call_1__concat_1", truncated_tail: str = ""
) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "List files in /a and /b"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "ls", "arguments": _concatenated_json(*payloads) + truncated_tail},
                },
                {
                    "id": sibling_id,
                    "type": "function",
                    "function": {"name": "ls", "arguments": '{"path": "/c"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"},
        {"role": "tool", "tool_call_id": sibling_id, "content": "c.txt"},
    ]


_UNSPLIT_TURN_REUSING_CALL_1 = (
    {"role": "user", "content": "List files in /z"},
    {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "ls", "arguments": '{"path": "/z"}'}}],
    },
    {"role": "tool", "tool_call_id": "call_1", "content": "z.txt"},
)


async def _bedrock_converse_messages(messages: list[dict[str, object]], use_async: bool) -> list[dict[str, object]]:
    model = "anthropic.claude-sonnet-4-5-20250929-v1:0"
    if use_async:
        return await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(messages, model, "bedrock")
    return _bedrock_converse_messages_pt(messages, model, "bedrock")


def _bedrock_tool_use_ids(message: dict[str, object]) -> list[str]:
    return [block["toolUse"]["toolUseId"] for block in message["content"] if "toolUse" in block]


def _bedrock_results_by_id(message: dict[str, object]) -> dict[str, object]:
    return {
        block["toolResult"]["toolUseId"]: block["toolResult"]["content"]
        for block in message["content"]
        if "toolResult" in block
    }


def test_anthropic_messages_pt_splits_concatenated_tool_arguments_and_answers_every_tool_use():
    messages = _history_with_concatenated_tool_arguments({"path": "/a"}, {"path": "/b"})

    _, assistant, tool_results = anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")

    tool_uses = [block for block in assistant["content"] if block["type"] == "tool_use"]
    assert [block["input"] for block in tool_uses] == [{"path": "/a"}, {"path": "/b"}, {"path": "/c"}]
    tool_use_ids = [block["id"] for block in tool_uses]
    assert len(set(tool_use_ids)) == 3
    results_by_id = {block["tool_use_id"]: block["content"] for block in tool_results["content"]}
    assert results_by_id == {tool_use_ids[0]: "a.txt", tool_use_ids[1]: "a.txt", tool_use_ids[2]: "c.txt"}


def test_anthropic_messages_pt_rejects_truncated_concatenated_tool_arguments():
    messages = _history_with_concatenated_tool_arguments({"path": "/a"}, {"path": "/b"}, truncated_tail='{"path": ')

    with pytest.raises(ValueError, match="Failed to parse tool call arguments for tool 'ls'"):
        anthropic_messages_pt(messages, model="claude-sonnet-4-5", llm_provider="anthropic")


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_messages_pt_answers_every_tool_use_split_from_concatenated_arguments(use_async: bool):
    messages = _history_with_concatenated_tool_arguments({"path": "/a"}, {"path": "/b"}, sibling_id="call_1_1")

    _, assistant, tool_results = await _bedrock_converse_messages(messages, use_async)

    tool_uses = [block["toolUse"] for block in assistant["content"] if "toolUse" in block]
    assert [block["input"] for block in tool_uses] == [{"path": "/a"}, {"path": "/b"}, {"path": "/c"}]
    tool_use_ids = _bedrock_tool_use_ids(assistant)
    assert len(set(tool_use_ids)) == 3
    assert _bedrock_results_by_id(tool_results) == {
        tool_use_ids[0]: [{"text": "a.txt"}],
        tool_use_ids[1]: [{"text": "a.txt"}],
        tool_use_ids[2]: [{"text": "c.txt"}],
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_messages_pt_copies_results_only_into_the_turn_that_split(use_async: bool):
    messages = [
        *_UNSPLIT_TURN_REUSING_CALL_1,
        *_history_with_concatenated_tool_arguments({"path": "/a"}, {"path": "/b"}),
    ]

    _, unsplit_assistant, unsplit_results, split_assistant, split_results = await _bedrock_converse_messages(
        messages, use_async
    )

    assert _bedrock_results_by_id(unsplit_results) == {_bedrock_tool_use_ids(unsplit_assistant)[0]: [{"text": "z.txt"}]}
    assert set(_bedrock_results_by_id(split_results)) == set(_bedrock_tool_use_ids(split_assistant))


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_messages_pt_rejects_more_split_tool_uses_than_the_cap(use_async: bool):
    payloads = [{"path": f"/{index}"} for index in range(MAX_SALVAGED_TOOL_ARGUMENT_OBJECTS + 1)]
    messages = _history_with_concatenated_tool_arguments(*payloads)

    with pytest.raises(litellm.BadRequestError, match="concatenated JSON argument objects"):
        await _bedrock_converse_messages(messages, use_async)


_CALL_1_SPLIT_IN_TWO = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        {"id": "call.1", "type": "function", "function": {"name": "ls", "arguments": '{"path": "/a"}{"path": "/b"}'}}
    ],
}
_CALL_1_REPEATED_IN_ONE_TURN = (
    {"role": "user", "content": "List files in /a and /b"},
    _CALL_1_SPLIT_IN_TWO,
    _CALL_1_SPLIT_IN_TWO,
    {"role": "tool", "tool_call_id": "call.1", "content": "a.txt"},
)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", [False, True])
async def test_bedrock_converse_messages_pt_answers_a_split_call_repeated_in_one_turn(use_async: bool):
    _, assistant, tool_results = await _bedrock_converse_messages(list(_CALL_1_REPEATED_IN_ONE_TURN), use_async)

    assert set(_bedrock_results_by_id(tool_results)) == set(_bedrock_tool_use_ids(assistant))


def test_anthropic_messages_pt_answers_a_split_call_with_an_unsanitized_id_repeated_in_one_turn():
    _, assistant, tool_results = anthropic_messages_pt(
        list(_CALL_1_REPEATED_IN_ONE_TURN), model="claude-sonnet-4-5", llm_provider="anthropic"
    )

    tool_use_ids = {block["id"] for block in assistant["content"] if block["type"] == "tool_use"}
    assert len(tool_use_ids) == 2
    assert {block["tool_use_id"] for block in tool_results["content"]} == tool_use_ids


def test_anthropic_messages_pt_copies_results_only_into_the_turn_that_split():
    messages = [
        *_UNSPLIT_TURN_REUSING_CALL_1,
        *_history_with_concatenated_tool_arguments({"path": "/a"}, {"path": "/b"}),
    ]

    _, unsplit_assistant, unsplit_results, split_assistant, split_results = anthropic_messages_pt(
        messages, model="claude-sonnet-4-5", llm_provider="anthropic"
    )

    assert [block["tool_use_id"] for block in unsplit_results["content"] if block["type"] == "tool_result"] == [
        block["id"] for block in unsplit_assistant["content"] if block["type"] == "tool_use"
    ]
    assert {block["tool_use_id"] for block in split_results["content"]} == {
        block["id"] for block in split_assistant["content"] if block["type"] == "tool_use"
    }


@pytest.mark.parametrize("tool_call_id", [5, ["srvtoolu_"]], ids=["int", "list"])
@pytest.mark.parametrize("rewrites_tool_use_ids", [True, False], ids=["renamed", "callers"])
def test_a_tool_message_whose_tool_call_id_is_not_a_string_is_refused_whether_or_not_ids_are_renamed(
    tool_call_id: object, rewrites_tool_use_ids: bool
) -> None:
    messages: Final = [
        {"role": "user", "content": "weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": tool_call_id, "content": "sunny"},
    ]
    with pytest.raises(TypeError):
        anthropic_messages_pt(
            messages=messages,  # pyright: ignore[reportArgumentType]  # the malformed id a caller can send
            model="claude-sonnet-4-5",
            llm_provider="anthropic",
            rewrites_tool_use_ids=rewrites_tool_use_ids,
        )


def test_custom_prompt_keeps_every_text_part_including_bare_strings():
    prompt: Final = custom_prompt(
        role_dict={"user": {"pre_message": "[INST] ", "post_message": " [/INST]"}},
        messages=[
            {
                "role": "user",
                "content": ["Hello, ", "some text here, ", {"type": "text", "text": "and a typed part"}],
            }
        ],
    )

    assert prompt == "[INST] Hello, some text here, and a typed part [/INST]"


_DOUBLE_ENCODED_TOOL_INPUT: Final = {"method": "POST", "path": "/studies/test/scenarios", "body": {"title": "SC1"}}


@pytest.mark.parametrize(
    ("arguments", "expected_input"),
    [
        pytest.param(json.dumps(_DOUBLE_ENCODED_TOOL_INPUT), _DOUBLE_ENCODED_TOOL_INPUT, id="encoded-once"),
        pytest.param(
            json.dumps(json.dumps(_DOUBLE_ENCODED_TOOL_INPUT)), _DOUBLE_ENCODED_TOOL_INPUT, id="encoded-twice"
        ),
        pytest.param(json.dumps("plain text"), "plain text", id="plain-string-kept"),
        pytest.param(json.dumps(json.dumps([1, 2])), json.dumps([1, 2]), id="string-holding-a-list-kept"),
    ],
)
def test_anthropic_messages_pt_replays_tool_call_arguments_as_tool_use_input(
    arguments: str, expected_input: object
) -> None:
    messages: Final[list[AllMessageValues]] = [
        {"role": "user", "content": "Create scenario SC1"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "toolu_test", "type": "function", "function": {"name": "execute", "arguments": arguments}}
            ],
        },
        {"role": "tool", "tool_call_id": "toolu_test", "content": "done"},
    ]

    replayed: Final = anthropic_messages_pt(messages=messages, model="claude-haiku-4-5", llm_provider="azure_ai")

    assert [block["input"] for block in replayed[1]["content"] if block["type"] == "tool_use"] == [expected_input]


_LATE_SEARCH_RESULT: Final = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_late",
    "content": [
        {"type": "web_search_result", "url": "https://rates.example", "title": "Rates", "encrypted_content": "e"}
    ],
}


def _search_beside_a_client_tool_then_a_turn_holding(
    search_results: Sequence[object], later_content: object
) -> list[dict[str, object]]:
    return [
        {"role": "user", "content": "Search the rate and run both stages."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "toolu_one", "type": "function", "function": {"name": "exec_command", "arguments": "{}"}}
            ],
            "provider_specific_fields": {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_late",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "usd to php"}'},
                    }
                ]
            },
        },
        {"role": "tool", "tool_call_id": "toolu_one", "content": "one"},
        {
            "role": "assistant",
            "content": later_content,
            "provider_specific_fields": {"web_search_results": list(search_results)},
        },
        {"role": "user", "content": "Summarize."},
    ]


def _assistant_blocks(messages: Sequence[Mapping[str, object]]) -> list[list[tuple[object, object]]]:
    return [
        [
            (block["type"], block.get("id") or block.get("tool_use_id") or block.get("text"))
            for block in message["content"]
        ]
        for message in messages
        if message["role"] == "assistant"
    ]


_LATE_RESULT_THEN_TEXT: Final = [("web_search_tool_result", "srvtoolu_late"), ("text", "Stage two.")]


@pytest.mark.parametrize(
    ("search_results", "later_content", "second_assistant_turn"),
    [
        ([_LATE_SEARCH_RESULT], "Stage two.", _LATE_RESULT_THEN_TEXT),
        ([{**_LATE_SEARCH_RESULT, "tool_use_id": "srvtoolu_never_sent"}], "Stage two.", [("text", "Stage two.")]),
        ([{**_LATE_SEARCH_RESULT, "tool_use_id": ["srvtoolu_late"]}], "Stage two.", [("text", "Stage two.")]),
        (
            [_LATE_SEARCH_RESULT],
            [_LATE_SEARCH_RESULT, {"type": "text", "text": "Stage two."}],
            _LATE_RESULT_THEN_TEXT,
        ),
    ],
    ids=[
        "answers_the_earlier_search",
        "has_no_search_to_answer",
        "has_a_malformed_tool_use_id",
        "already_answers_it_in_its_content",
    ],
)
def test_anthropic_messages_pt_sends_a_search_result_back_in_the_later_turn_that_received_it(
    search_results: Sequence[object], later_content: object, second_assistant_turn: list[tuple[str, str]]
) -> None:
    sent: Final = anthropic_messages_pt(
        messages=_search_beside_a_client_tool_then_a_turn_holding(search_results, later_content),
        model="claude-sonnet-5-5",
        llm_provider="anthropic",
    )

    assert _assistant_blocks(sent) == [
        [("server_tool_use", "srvtoolu_late"), ("tool_use", "toolu_one")],
        second_assistant_turn,
    ], "a result is replayed only in answer to a server_tool_use an earlier turn left unanswered"


_DEPLOY_CALL: Final = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {"id": "call_deploy", "type": "function", "index": 0, "function": {"name": "deploy", "arguments": "{}"}}
    ],
}


def _deploy_function_response(message: ChatCompletionToolMessage) -> object:
    part: Final = cast(Mapping[str, Mapping[str, object]], convert_to_gemini_tool_call_result(message, _DEPLOY_CALL))
    return part["function_response"]["response"]


@pytest.mark.parametrize(
    ("content", "error"),
    [
        pytest.param("exit code 1: migration failed", "exit code 1: migration failed", id="text"),
        pytest.param(
            '{"code": 1, "reason": "migration failed"}', {"code": 1, "reason": "migration failed"}, id="json_object"
        ),
        pytest.param('["migration failed"]', '["migration failed"]', id="json_array"),
        pytest.param("", True, id="empty"),
        pytest.param("  ", True, id="blank"),
    ],
)
def test_a_failed_tool_result_reaches_gemini_under_response_error(content: str, error: object) -> None:
    failed: Final = ChatCompletionToolMessage(role="tool", tool_call_id="call_deploy", content=content, is_error=True)
    succeeded: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content=content, is_error=False
    )
    unflagged: Final = ChatCompletionToolMessage(role="tool", tool_call_id="call_deploy", content=content)

    assert _deploy_function_response(failed) == {"error": error}
    assert _deploy_function_response(succeeded) == _deploy_function_response(unflagged)
    assert "error" not in cast(Mapping[str, object], _deploy_function_response(unflagged))


def _bedrock_deploy_result(model: str, tool_message: ChatCompletionToolMessage) -> object:
    turns: Final = _bedrock_converse_messages_pt(
        [{"role": "user", "content": "deploy to prod"}, _DEPLOY_CALL, tool_message], model, "bedrock"
    )
    return turns[-1]["content"][0].get("toolResult")


@pytest.mark.parametrize(
    "model",
    ["us.amazon.nova-2-lite-v1:0", "converse/us.anthropic.claude-haiku-5-5", "anthropic.claude-sonnet-5-5"],
)
def test_a_failed_tool_result_reaches_bedrock_claude_and_nova_with_status_error(model: str) -> None:
    failed: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content="exit code 1: migration failed", is_error=True
    )
    succeeded: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content="exit code 1: migration failed", is_error=False
    )

    assert _bedrock_deploy_result(model, failed) == {
        "content": [{"text": "exit code 1: migration failed"}],
        "toolUseId": "call_deploy",
        "status": "error",
    }
    assert "status" not in cast(Mapping[str, object], _bedrock_deploy_result(model, succeeded))


_ONE_PIXEL_PNG: Final = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)


def test_a_failed_tool_result_with_an_image_reaches_bedrock_claude_marked_in_text_without_status() -> None:
    parts: Final = [
        {"type": "text", "text": "screenshot of the failed deploy"},
        {"type": "image_url", "image_url": {"url": _ONE_PIXEL_PNG}},
    ]
    failed: Final = ChatCompletionToolMessage(role="tool", tool_call_id="call_deploy", content=parts, is_error=True)
    succeeded: Final = ChatCompletionToolMessage(role="tool", tool_call_id="call_deploy", content=parts)

    model: Final = "converse/us.anthropic.claude-haiku-5-5"
    failed_result: Final = cast(Mapping[str, object], _bedrock_deploy_result(model, failed))
    succeeded_result: Final = cast(Mapping[str, object], _bedrock_deploy_result(model, succeeded))

    assert "status" not in failed_result
    assert failed_result["content"] == [{"text": "[tool error]"}, *cast(list[object], succeeded_result["content"])]


def test_a_failed_tool_result_with_search_results_reaches_bedrock_claude_like_a_succeeded_one() -> None:
    search_results: Final = [
        {"source": "kb://refunds", "title": "Refund policy", "content": [{"text": "Index was partial."}]}
    ]
    succeeded: Final = {
        "role": "tool",
        "tool_call_id": "call_deploy",
        "content": "search timed out",
        "search_results": search_results,
    }
    failed: Final = {**succeeded, "is_error": True}

    model: Final = "converse/us.anthropic.claude-haiku-5-5"

    assert _bedrock_deploy_result(model, cast(ChatCompletionToolMessage, failed)) == _bedrock_deploy_result(
        model, cast(ChatCompletionToolMessage, succeeded)
    )


@pytest.mark.parametrize("image_first", [True, False])
def test_two_failed_results_for_one_call_one_with_an_image_reach_bedrock_claude_marked_without_status(
    image_first: bool,
) -> None:
    text_failure: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content="exit code 1", is_error=True
    )
    image_failure: Final = ChatCompletionToolMessage(
        role="tool",
        tool_call_id="call_deploy",
        content=[{"type": "image_url", "image_url": {"url": _ONE_PIXEL_PNG}}],
        is_error=True,
    )
    results: Final = (image_failure, text_failure) if image_first else (text_failure, image_failure)

    turns: Final = _bedrock_converse_messages_pt(
        [{"role": "user", "content": "deploy to prod"}, _DEPLOY_CALL, *results],
        "converse/us.anthropic.claude-haiku-5-5",
        "bedrock",
    )
    tool_result: Final = cast(Mapping[str, object], turns[-1]["content"][0].get("toolResult"))

    assert "status" not in tool_result
    assert cast(list[object], tool_result["content"])[0] == {"text": "[tool error]"}


@pytest.mark.parametrize("failure_first", [True, False])
def test_a_failed_result_repeating_a_succeeded_one_for_the_same_call_reaches_bedrock_claude_as_failed(
    failure_first: bool,
) -> None:
    succeeded: Final = ChatCompletionToolMessage(role="tool", tool_call_id="call_deploy", content="exit code 1")
    failed: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content="exit code 1", is_error=True
    )
    results: Final = (failed, succeeded) if failure_first else (succeeded, failed)

    turns: Final = _bedrock_converse_messages_pt(
        [{"role": "user", "content": "deploy to prod"}, _DEPLOY_CALL, *results],
        "converse/us.anthropic.claude-haiku-5-5",
        "bedrock",
    )

    assert cast(Mapping[str, object], turns[-1]["content"][0].get("toolResult"))["status"] == "error"


@pytest.mark.parametrize(
    "model",
    [
        "us.meta.llama4-maverick-17b-instruct-v1:0",
        "deepseek.v3-v1:0",
        "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/deploy",
    ],
)
def test_a_bedrock_model_without_tool_result_status_gets_none(model: str) -> None:
    failed: Final = ChatCompletionToolMessage(
        role="tool", tool_call_id="call_deploy", content="exit code 1: migration failed", is_error=True
    )

    assert "status" not in cast(Mapping[str, object], _bedrock_deploy_result(model, failed))


def test_anthropic_messages_pt_keeps_an_unrun_web_search_after_the_tool_call_claude_wrote_before_it():
    """Claude signs later thinking over the order it wrote, so a reply of thinking, a tool call
    and a web search it has not run yet must be sent back in that order."""
    messages: Final = [
        {"role": "user", "content": "Save a note, and search for the current Python version."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_01Note",
                    "type": "function",
                    "function": {"name": "save_note", "arguments": '{"text": "started research"}'},
                    "caller": {"type": "direct"},
                }
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "Both at once.", "signature": "signed"}],
            "provider_specific_fields": {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_01Search",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "current Python version"}'},
                        "caller": {"type": "direct"},
                    }
                ]
            },
        },
        {"role": "tool", "tool_call_id": "toolu_01Note", "content": "saved"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-opus-5-6", llm_provider="anthropic")

    assert result[1]["content"] == [
        {"type": "thinking", "thinking": "Both at once.", "signature": "signed"},
        {"type": "tool_use", "id": "toolu_01Note", "name": "save_note", "input": {"text": "started research"}},
        {
            "type": "server_tool_use",
            "id": "srvtoolu_01Search",
            "name": "web_search",
            "input": {"query": "current Python version"},
        },
    ]


@pytest.mark.parametrize(
    ("server_tool_name", "server_tool_input"),
    [("web_search", {"query": "current Python version"}), ("code_execution", {"code": "print(1)"})],
)
def test_anthropic_messages_pt_keeps_an_unrun_server_call_before_the_tool_call_claude_wrote_after_it(
    server_tool_name: str, server_tool_input: dict[str, str]
) -> None:
    """Claude can also write the unrun server call first. The ``index`` of each call records the
    order it wrote, and later signed thinking is rejected when the calls go back in another order."""
    messages: Final = [
        {"role": "user", "content": "Search for the current Python version, and save a note."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "toolu_01Note",
                    "type": "function",
                    "function": {"name": "save_note", "arguments": '{"text": "started research"}'},
                    "index": 2,
                    "caller": {"type": "direct"},
                }
            ],
            "thinking_blocks": [{"type": "thinking", "thinking": "Both at once.", "signature": "signed"}],
            "provider_specific_fields": {
                "server_tool_calls": [
                    {
                        "id": "srvtoolu_01First",
                        "type": "function",
                        "function": {"name": server_tool_name, "arguments": json.dumps(server_tool_input)},
                        "index": 1,
                        "caller": {"type": "direct"},
                    }
                ]
            },
        },
        {"role": "tool", "tool_call_id": "toolu_01Note", "content": "saved"},
    ]

    result: Final = anthropic_messages_pt(messages=messages, model="claude-opus-5-6", llm_provider="anthropic")

    assert result[1]["content"] == [
        {"type": "thinking", "thinking": "Both at once.", "signature": "signed"},
        {"type": "server_tool_use", "id": "srvtoolu_01First", "name": server_tool_name, "input": server_tool_input},
        {"type": "tool_use", "id": "toolu_01Note", "name": "save_note", "input": {"text": "started research"}},
    ]


def test_blank_text_between_thinking_blocks_is_not_sent_as_its_own_text_block() -> None:
    turn: Final = {**TURN, "content": "\n\nDone.", "thinking_blocks": [FIRST, {**SECOND, "text_offset": 2}]}
    replayed: Final = anthropic_messages_pt([MESSAGES[0], turn, MESSAGES[2]], "claude-opus-5-6", "anthropic")

    assert replayed[1]["content"] == [FIRST, SECOND, {"type": "text", "text": "Done."}]
