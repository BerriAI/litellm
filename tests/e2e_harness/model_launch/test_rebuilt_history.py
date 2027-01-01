from __future__ import annotations

from typing import Final

from model_launch.rebuilt_history import content_as_parts, kept_fields_only, split_tool_turn, without_thinking_blocks
from openai.types.chat import ChatCompletionMessage

CALLS: Final = [
    {"id": "call_1", "type": "function", "function": {"name": "get_inventory", "arguments": '{"warehouse": "Linz"}'}}
]
BLOCK: Final = {
    "type": "thinking",
    "thinking": "",
    "signature": "sig",
    "text_offset": 5,
    "index": 1,
    "provider_specific_fields": {"kind": "narration"},
}


def _message(**fields: object) -> ChatCompletionMessage:
    return ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": "Plan.",
            "tool_calls": CALLS,
            "thinking_blocks": [BLOCK],
            "reasoning_content": "weighing it",
            "provider_specific_fields": {"thinking_blocks": [BLOCK]},
            **fields,
        }
    )


def test_a_client_that_keeps_only_some_fields_drops_text_offset_and_every_extra() -> None:
    assert kept_fields_only(_message()) == (
        {
            "role": "assistant",
            "content": "Plan.",
            "tool_calls": CALLS,
            "thinking_blocks": [{"type": "thinking", "thinking": "", "signature": "sig"}],
        },
    )


def test_a_client_that_sends_content_as_parts_keeps_everything_else() -> None:
    (rebuilt,) = content_as_parts(_message())
    assert rebuilt.get("content") == [{"type": "text", "text": "Plan."}]
    assert rebuilt.get("thinking_blocks") == [BLOCK]
    assert rebuilt.get("tool_calls") == CALLS


def test_a_client_that_splits_a_tool_turn_sends_the_text_then_the_calls() -> None:
    text_part, calls_part = split_tool_turn(_message())
    assert "tool_calls" not in text_part
    assert text_part.get("content") == "Plan."
    assert text_part.get("thinking_blocks") == [BLOCK]
    assert calls_part == {"role": "assistant", "content": None, "tool_calls": CALLS}


def test_a_turn_without_calls_is_not_split() -> None:
    assert len(split_tool_turn(_message(tool_calls=None))) == 1


def test_a_client_that_drops_thinking_blocks_keeps_the_rest() -> None:
    (rebuilt,) = without_thinking_blocks(_message())
    assert "thinking_blocks" not in rebuilt
    assert rebuilt.get("content") == "Plan."
    assert rebuilt.get("tool_calls") == CALLS
