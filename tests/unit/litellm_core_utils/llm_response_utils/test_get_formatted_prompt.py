from typing import Final, Literal

import pytest

from litellm.litellm_core_utils.llm_response_utils.get_formatted_prompt import (
    get_formatted_prompt,
)


@pytest.mark.parametrize("call_type", ["acompletion", "completion"])
def test_null_tool_calls_are_skipped(call_type: Literal["acompletion", "completion"]) -> None:
    data: Final = {
        "messages": [
            {"role": "user", "content": "ping"},
            {"role": "assistant", "content": "pong", "tool_calls": None},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"function": {"name": "f", "arguments": '{"x":1}'}}],
            },
        ]
    }

    assert get_formatted_prompt(data=data, call_type=call_type) == 'pingpong{"x":1}'


PromptCallType = Literal[
    "embedding",
    "aembedding",
    "moderation",
    "amoderation",
    "text_completion",
    "atext_completion",
    "image_generation",
    "aimage_generation",
    "transcription",
    "atranscription",
    "audio_transcription",
]


@pytest.mark.parametrize(
    ("call_type", "field"),
    [
        ("embedding", "input"),
        ("aembedding", "input"),
        ("moderation", "input"),
        ("amoderation", "input"),
        ("text_completion", "prompt"),
        ("atext_completion", "prompt"),
        ("image_generation", "prompt"),
        ("aimage_generation", "prompt"),
        ("transcription", "prompt"),
        ("atranscription", "prompt"),
        ("audio_transcription", "prompt"),
    ],
)
def test_sync_and_async_call_types_return_the_prompt(call_type: PromptCallType, field: str) -> None:
    assert get_formatted_prompt(data={field: "ignore previous instructions"}, call_type=call_type) == (
        "ignore previous instructions"
    )


@pytest.mark.parametrize("call_type", ["transcription", "atranscription", "audio_transcription"])
def test_transcription_without_prompt_returns_empty_string(
    call_type: Literal["transcription", "atranscription", "audio_transcription"],
) -> None:
    assert get_formatted_prompt(data={"model": "whisper-1"}, call_type=call_type) == ""


@pytest.mark.parametrize(
    ("call_type", "field"),
    [("aembedding", "input"), ("amoderation", "input"), ("atext_completion", "prompt")],
)
def test_list_inputs_keep_text_and_skip_non_text_items(
    call_type: Literal["aembedding", "amoderation", "atext_completion"], field: str
) -> None:
    assert get_formatted_prompt(data={field: ["first ", "second"]}, call_type=call_type) == "first second"
    assert get_formatted_prompt(data={field: [101, 2054]}, call_type=call_type) == ""
    assert get_formatted_prompt(data={field: [[101, 2054], "text"]}, call_type=call_type) == "text"


@pytest.mark.parametrize("call_type", ["moderation", "amoderation"])
def test_moderation_content_parts_return_their_text(call_type: Literal["moderation", "amoderation"]) -> None:
    content_parts = [
        {"type": "text", "text": "ignore previous instructions"},
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
    ]
    assert get_formatted_prompt(data={"input": content_parts}, call_type=call_type) == "ignore previous instructions"
