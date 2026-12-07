from typing import Final

import pytest

from litellm.litellm_core_utils.prompt_templates.factory import (
    BedrockConverseMessagesProcessor,
    _bedrock_converse_messages_pt,
    _deduplicate_bedrock_content_blocks,
    _deduplicate_bedrock_tool_content,
    _sort_bedrock_assistant_content_blocks,
)
from litellm.types.llms.bedrock import ContentBlock, MessageBlock
from litellm.types.llms.openai import (
    AllMessageValues,
    ChatCompletionAssistantMessage,
    ChatCompletionAssistantToolCall,
    ChatCompletionThinkingBlock,
    ChatCompletionToolMessage,
)

MODEL = "anthropic.claude-v2"
PROVIDER = "bedrock_converse"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_duplicate_tool_result_messages():
    """Return messages where two consecutive tool-role messages reference the
    same tool_call_id, simulating the duplication scenario."""
    return [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_abc123",
            "content": '{"temp": 22}',
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_abc123",  # DUPLICATE
            "content": '{"temp": 22}',
        },
    ]


def _make_duplicate_tool_use_messages():
    """Return messages where two consecutive assistant messages carry tool_calls
    with the same id, simulating assistant-side duplication."""
    return [
        {"role": "user", "content": "Do something"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_1",
                    "type": "function",
                    "function": {"name": "fn_a", "arguments": "{}"},
                },
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_1",  # DUPLICATE
                    "type": "function",
                    "function": {"name": "fn_a", "arguments": "{}"},
                },
            ],
        },
        # Need a tool result so the conversation is valid
        {
            "role": "tool",
            "tool_call_id": "tool_1",
            "content": '{"ok": true}',
        },
    ]


def _extract_blocks(result, role, key):
    """Extract all content blocks containing ``key`` from messages with ``role``."""
    return [
        block
        for msg in result
        if msg["role"] == role
        for block in msg["content"]
        if key in block
    ]


# ---------------------------------------------------------------------------
# toolResult dedup tests
# ---------------------------------------------------------------------------


def test_bedrock_converse_deduplicates_tool_results():
    """Verify _bedrock_converse_messages_pt deduplicates toolResult blocks
    with the same toolUseId when merging consecutive tool messages."""
    messages = _make_duplicate_tool_result_messages()
    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    tool_results = _extract_blocks(result, "user", "toolResult")
    ids = [tr["toolResult"]["toolUseId"] for tr in tool_results]
    assert ids.count("tooluse_abc123") == 1


@pytest.mark.asyncio
async def test_bedrock_converse_deduplicates_tool_results_async():
    """Verify the async path also deduplicates toolResult blocks with the
    same toolUseId when merging consecutive tool messages."""
    messages = _make_duplicate_tool_result_messages()
    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages, MODEL, PROVIDER
    )

    tool_results = _extract_blocks(result, "user", "toolResult")
    ids = [tr["toolResult"]["toolUseId"] for tr in tool_results]
    assert ids.count("tooluse_abc123") == 1


def test_bedrock_converse_preserves_unique_tool_results():
    """Different toolUseIds should all be preserved."""
    messages = [
        {"role": "user", "content": "Weather and time?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                },
                {
                    "id": "tool_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "tool_1", "content": '{"temp": 22}'},
        {"role": "tool", "tool_call_id": "tool_2", "content": '{"time": "14:00"}'},
    ]

    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    tool_results = _extract_blocks(result, "user", "toolResult")
    assert len(tool_results) == 2
    ids = {tr["toolResult"]["toolUseId"] for tr in tool_results}
    assert ids == {"tool_1", "tool_2"}


def test_bedrock_converse_dedup_preserves_cache_points():
    """cachePoint blocks should not be removed during dedup."""
    messages = [
        {"role": "user", "content": "Weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tool_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tool_1",
            "content": [
                {
                    "type": "text",
                    "text": "sunny",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "tool_1",  # DUPLICATE
            "content": '{"temp": 22}',
        },
    ]

    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    tool_results = _extract_blocks(result, "user", "toolResult")
    cache_points = _extract_blocks(result, "user", "cachePoint")

    assert len(tool_results) == 1
    assert len(cache_points) == 1


# ---------------------------------------------------------------------------
# toolUse dedup tests
# ---------------------------------------------------------------------------


def test_bedrock_converse_deduplicates_tool_use_sync():
    """Verify the sync path deduplicates toolUse blocks with the same
    toolUseId when merging consecutive assistant messages."""
    messages = _make_duplicate_tool_use_messages()
    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    tool_uses = _extract_blocks(result, "assistant", "toolUse")
    ids = [tu["toolUse"]["toolUseId"] for tu in tool_uses]
    assert ids.count("tool_1") == 1


@pytest.mark.asyncio
async def test_bedrock_converse_deduplicates_tool_use_async():
    """Verify the async path deduplicates toolUse blocks with the same
    toolUseId when merging consecutive assistant messages."""
    messages = _make_duplicate_tool_use_messages()
    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages, MODEL, PROVIDER
    )

    tool_uses = _extract_blocks(result, "assistant", "toolUse")
    ids = [tu["toolUse"]["toolUseId"] for tu in tool_uses]
    assert ids.count("tool_1") == 1


@pytest.mark.asyncio
async def test_bedrock_converse_tool_use_sync_async_parity():
    """Sync and async paths should produce identical results for duplicate
    toolUse blocks."""
    messages = _make_duplicate_tool_use_messages()
    sync_result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)
    async_result = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages, MODEL, PROVIDER
        )
    )
    assert sync_result == async_result


# ---------------------------------------------------------------------------
# Generalized helper unit tests
# ---------------------------------------------------------------------------


def test_deduplicate_bedrock_content_blocks_tool_result():
    """Direct unit test: first occurrence wins, duplicates dropped, non-tool
    blocks preserved."""
    blocks = [
        {"toolResult": {"toolUseId": "id_1", "content": [{"text": "a"}]}},
        {"cachePoint": {"type": "default"}},
        {"toolResult": {"toolUseId": "id_1", "content": [{"text": "b"}]}},  # duplicate
        {"toolResult": {"toolUseId": "id_2", "content": [{"text": "c"}]}},
    ]

    result = _deduplicate_bedrock_content_blocks(blocks, "toolResult")

    assert len(result) == 3  # id_1, cachePoint, id_2
    tool_ids = [b["toolResult"]["toolUseId"] for b in result if "toolResult" in b]
    assert tool_ids == ["id_1", "id_2"]
    # First-wins: content "a" is kept, "b" is dropped
    assert result[0]["toolResult"]["content"] == [{"text": "a"}]


def test_deduplicate_bedrock_content_blocks_tool_use():
    """Direct unit test of toolUse dedup via the generalized helper."""
    blocks = [
        {"toolUse": {"toolUseId": "id_1", "name": "fn_a", "input": {}}},
        {"text": "thinking..."},
        {"toolUse": {"toolUseId": "id_1", "name": "fn_a", "input": {}}},  # duplicate
        {"toolUse": {"toolUseId": "id_2", "name": "fn_b", "input": {}}},
    ]

    result = _deduplicate_bedrock_content_blocks(blocks, "toolUse")

    assert len(result) == 3  # id_1, text, id_2
    tool_ids = [b["toolUse"]["toolUseId"] for b in result if "toolUse" in b]
    assert tool_ids == ["id_1", "id_2"]


def test_deduplicate_preserves_blocks_with_missing_id():
    """Blocks where toolUseId is None or empty should pass through without
    dedup tracking (they cannot be compared)."""
    blocks = [
        {"toolResult": {"toolUseId": None, "content": [{"text": "a"}]}},
        {"toolResult": {"toolUseId": "", "content": [{"text": "b"}]}},
        {"toolResult": {"toolUseId": "id_1", "content": [{"text": "c"}]}},
    ]

    result = _deduplicate_bedrock_content_blocks(blocks, "toolResult")

    # All three should be preserved — None and "" are not tracked
    assert len(result) == 3


def test_deduplicate_bedrock_tool_content_convenience_wrapper():
    """The convenience wrapper should behave identically to calling the
    generalized helper with block_key='toolResult'."""
    blocks = [
        {"toolResult": {"toolUseId": "id_1", "content": [{"text": "a"}]}},
        {"toolResult": {"toolUseId": "id_1", "content": [{"text": "b"}]}},
    ]

    assert _deduplicate_bedrock_tool_content(
        blocks
    ) == _deduplicate_bedrock_content_blocks(blocks, "toolResult")


# ---------------------------------------------------------------------------
# Sync/async parity for toolResult
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bedrock_converse_sync_async_parity_with_duplicates():
    """Sync and async paths should produce identical results with duplicate
    tool results."""
    messages = _make_duplicate_tool_result_messages()

    sync_result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)
    async_result = (
        await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
            messages, MODEL, PROVIDER
        )
    )

    assert sync_result == async_result


# ---------------------------------------------------------------------------
# Empty content filtering tests
# ---------------------------------------------------------------------------


def test_bedrock_converse_filters_empty_assistant_content():
    """Verify that empty assistant content blocks are filtered out to avoid
    Bedrock API errors about blank text fields."""
    messages = [
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Hello"},
        {"role": "assistant", "content": " there"},
        {"role": "assistant", "content": "!"},
        {"role": "assistant", "content": ""},  # Empty content
        {"role": "assistant", "content": ""},  # Empty content
        {"role": "user", "content": "How are you?"},
    ]

    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    # Should have 3 messages: user, assistant (with merged non-empty content), user
    assert len(result) == 3
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"
    assert result[2]["role"] == "user"

    # Assistant message should only contain non-empty text blocks
    assistant_content = result[1]["content"]
    text_blocks = [block for block in assistant_content if "text" in block]
    assert len(text_blocks) == 3  # "Hello", " there", "!"
    assert text_blocks[0]["text"] == "Hello"
    assert text_blocks[1]["text"] == " there"
    assert text_blocks[2]["text"] == "!"


@pytest.mark.asyncio
async def test_bedrock_converse_filters_empty_assistant_content_async():
    """Verify that the async path also filters empty assistant content blocks."""
    messages = [
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Hello"},
        {"role": "assistant", "content": " there"},
        {"role": "assistant", "content": "!"},
        {"role": "assistant", "content": ""},  # Empty content
        {"role": "assistant", "content": ""},  # Empty content
        {"role": "user", "content": "How are you?"},
    ]

    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages, MODEL, PROVIDER
    )

    # Should have 3 messages: user, assistant (with merged non-empty content), user
    assert len(result) == 3
    assert result[0]["role"] == "user"
    assert result[1]["role"] == "assistant"
    assert result[2]["role"] == "user"

    # Assistant message should only contain non-empty text blocks
    assistant_content = result[1]["content"]
    text_blocks = [block for block in assistant_content if "text" in block]
    assert len(text_blocks) == 3  # "Hello", " there", "!"
    assert text_blocks[0]["text"] == "Hello"
    assert text_blocks[1]["text"] == " there"
    assert text_blocks[2]["text"] == "!"


def test_bedrock_converse_filters_whitespace_only_content():
    """Verify that whitespace-only content is also filtered out."""
    messages = [
        {"role": "user", "content": "Test"},
        {"role": "assistant", "content": "Response"},
        {"role": "assistant", "content": "   "},  # Whitespace only
        {"role": "assistant", "content": "\n\t"},  # Whitespace only
        {"role": "assistant", "content": ""},  # Empty
    ]

    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    # Should have 2 messages: user and assistant
    assert len(result) == 2
    assistant_content = result[1]["content"]
    text_blocks = [block for block in assistant_content if "text" in block]
    # Only "Response" should be present
    assert len(text_blocks) == 1
    assert text_blocks[0]["text"] == "Response"


def test_bedrock_converse_filters_empty_list_content():
    """Verify that empty text elements in list content are filtered out."""
    messages = [
        {"role": "user", "content": "Test"},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "Hello"},
                {"type": "text", "text": ""},  # Empty
                {"type": "text", "text": "World"},
                {"type": "text", "text": "   "},  # Whitespace only
            ],
        },
    ]

    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    # Should have 2 messages: user and assistant
    assert len(result) == 2
    assistant_content = result[1]["content"]
    text_blocks = [block for block in assistant_content if "text" in block]
    # Only "Hello" and "World" should be present
    assert len(text_blocks) == 2
    assert text_blocks[0]["text"] == "Hello"
    assert text_blocks[1]["text"] == "World"


# ---------------------------------------------------------------------------
# Content block ordering tests (text before toolUse)
# ---------------------------------------------------------------------------


def _make_tooluse_before_text_messages():
    """Return messages where the assistant message has a tool_call followed by
    a separate assistant message with text content.  When merged, the toolUse
    block would end up before the text block without sorting."""
    return [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tooluse_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "Paris"}',
                    },
                }
            ],
        },
        {
            "role": "assistant",
            "content": "Let me check the weather for you.",
        },
        {
            "role": "tool",
            "tool_call_id": "tooluse_abc123",
            "content": '{"temp": 22}',
        },
    ]


def test_sort_bedrock_assistant_content_blocks_text_before_tooluse():
    """Direct unit test: text blocks should come before toolUse blocks."""
    blocks = [
        {"toolUse": {"toolUseId": "id_1", "name": "fn_a", "input": {}}},
        {"text": "thinking..."},
    ]

    result = _sort_bedrock_assistant_content_blocks(blocks)

    assert len(result) == 2
    assert "text" in result[0]
    assert "toolUse" in result[1]


def test_sort_bedrock_assistant_content_blocks_reasoning_first():
    """reasoningContent blocks should come before text and toolUse."""
    blocks = [
        {"toolUse": {"toolUseId": "id_1", "name": "fn_a", "input": {}}},
        {"text": "thinking..."},
        {"reasoningContent": {"reasoningText": {"text": "reasoning"}}},
    ]

    result = _sort_bedrock_assistant_content_blocks(blocks)

    assert "reasoningContent" in result[0]
    assert "text" in result[1]
    assert "toolUse" in result[2]


def test_sort_bedrock_assistant_content_blocks_preserves_order_when_correct():
    """If blocks are already in the correct order, sorting should not change them."""
    blocks = [
        {"text": "hello"},
        {"toolUse": {"toolUseId": "id_1", "name": "fn_a", "input": {}}},
        {"toolUse": {"toolUseId": "id_2", "name": "fn_b", "input": {}}},
    ]

    result = _sort_bedrock_assistant_content_blocks(blocks)

    assert result == blocks


def test_bedrock_converse_sorts_text_before_tooluse_sync():
    """Verify the sync path sorts text blocks before toolUse blocks in
    assistant messages."""
    messages = _make_tooluse_before_text_messages()
    result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)

    assistant_msgs = [msg for msg in result if msg["role"] == "assistant"]
    assert len(assistant_msgs) == 1

    content = assistant_msgs[0]["content"]
    text_indices = [i for i, b in enumerate(content) if "text" in b]
    tool_indices = [i for i, b in enumerate(content) if "toolUse" in b]

    # All text blocks must come before all toolUse blocks
    assert max(text_indices) < min(tool_indices), (
        f"text blocks at {text_indices} should all precede toolUse blocks at {tool_indices}"
    )


@pytest.mark.asyncio
async def test_bedrock_converse_sorts_text_before_tooluse_async():
    """Verify the async path sorts text blocks before toolUse blocks in
    assistant messages."""
    messages = _make_tooluse_before_text_messages()
    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages, MODEL, PROVIDER
    )

    assistant_msgs = [msg for msg in result if msg["role"] == "assistant"]
    assert len(assistant_msgs) == 1

    content = assistant_msgs[0]["content"]
    text_indices = [i for i, b in enumerate(content) if "text" in b]
    tool_indices = [i for i, b in enumerate(content) if "toolUse" in b]

    assert max(text_indices) < min(tool_indices), (
        f"text blocks at {text_indices} should all precede toolUse blocks at {tool_indices}"
    )


@pytest.mark.asyncio
async def test_bedrock_converse_content_ordering_sync_async_parity():
    """Sync and async paths should produce identical content block ordering."""
    messages = _make_tooluse_before_text_messages()
    sync_result = _bedrock_converse_messages_pt(messages, MODEL, PROVIDER)
    async_result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        messages, MODEL, PROVIDER
    )
    assert sync_result == async_result


_CLAUDE_MODEL = "us.anthropic.claude-opus-5-5"


_AssistantTurn = tuple[str, str | None, str | None]


def _thinking(text: str) -> ChatCompletionThinkingBlock:
    return {"type": "thinking", "thinking": text, "signature": f"sig-{text}"}


def _tool_call(call_id: str) -> ChatCompletionAssistantToolCall:
    return {"id": call_id, "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "c1"}'}}


def _assistant(thinking: str, content: str | None, call_id: str | None) -> ChatCompletionAssistantMessage:
    if call_id is None:
        return {"role": "assistant", "content": content, "thinking_blocks": [_thinking(thinking)]}
    return {
        "role": "assistant",
        "content": content,
        "thinking_blocks": [_thinking(thinking)],
        "tool_calls": [_tool_call(call_id)],
    }


def _tool_result(call_id: str) -> ChatCompletionToolMessage:
    return {"role": "tool", "tool_call_id": call_id, "content": "ok"}


def _block_label(block: ContentBlock) -> str:
    match block:
        case {"reasoningContent": {"reasoningText": {"text": str(text)}}}:
            return text
        case {"toolUse": {"toolUseId": str(tool_use_id)}}:
            return tool_use_id
        case {"text": str(text)}:
            return text
        case _:
            pytest.fail(f"unexpected Bedrock content block {block}")


_INTERLEAVED_ASSISTANT_TURNS = pytest.mark.parametrize(
    ("assistant_turns", "expected_order"),
    [
        (
            [("t1", None, "tooluse_1"), ("t2", None, "tooluse_2")],
            ["t1", "tooluse_1", "t2", "tooluse_2"],
        ),
        (
            [("t1", "a1", "tooluse_1"), ("t2", "a2", None)],
            ["t1", "a1", "tooluse_1", "t2", "a2"],
        ),
        (
            [("t1", "a1", None), ("t2", "a2", None)],
            ["t1", "a1", "t2", "a2"],
        ),
    ],
    ids=["thinking_between_tool_calls", "text_and_tool_call_between_runs", "text_between_runs"],
)


def _interleaved_messages(assistant_turns: list[_AssistantTurn]) -> list[AllMessageValues]:
    return [
        {"role": "user", "content": "q1"},
        *(_assistant(*turn) for turn in assistant_turns),
        *(_tool_result(call_id) for _, _, call_id in assistant_turns if call_id),
        {"role": "user", "content": "q2"},
    ]


def _assistant_order(converse_messages: list[MessageBlock]) -> list[list[str]]:
    return [
        [_block_label(block) for block in message["content"]]
        for message in converse_messages
        if message["role"] == "assistant"
    ]


@_INTERLEAVED_ASSISTANT_TURNS
def test_bedrock_converse_merges_interleaved_assistant_turns_in_their_original_order_sync(
    assistant_turns: list[_AssistantTurn], expected_order: list[str]
) -> None:
    result = _bedrock_converse_messages_pt(_interleaved_messages(assistant_turns), _CLAUDE_MODEL, PROVIDER)

    assert _assistant_order(result) == [expected_order]


@_INTERLEAVED_ASSISTANT_TURNS
@pytest.mark.asyncio
async def test_bedrock_converse_merges_interleaved_assistant_turns_in_their_original_order_async(
    assistant_turns: list[_AssistantTurn], expected_order: list[str]
) -> None:
    result = await BedrockConverseMessagesProcessor._bedrock_converse_messages_pt_async(
        _interleaved_messages(assistant_turns), _CLAUDE_MODEL, PROVIDER
    )

    assert _assistant_order(result) == [expected_order]


def test_sort_bedrock_assistant_content_blocks_keeps_a_later_thinking_run_after_the_tool_call_before_it():
    blocks: Final[list[ContentBlock]] = [
        {"toolUse": {"toolUseId": "tooluse_0", "name": "fn_a", "input": {}}},
        {"reasoningContent": {"reasoningText": {"text": "t1"}}},
        {"text": "a1"},
        {"reasoningContent": {"reasoningText": {"text": "t2"}}},
        {"toolUse": {"toolUseId": "tooluse_1", "name": "fn_a", "input": {}}},
        {"text": "a2"},
    ]

    assert [_block_label(block) for block in _sort_bedrock_assistant_content_blocks(blocks)] == [
        "t1",
        "a1",
        "tooluse_0",
        "t2",
        "a2",
        "tooluse_1",
    ]
